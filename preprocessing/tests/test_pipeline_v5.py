from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from mstg.data import ANGLES, assign, digest, read_csv, save_csv
from mstg.profiles import verify_portable
from preprocessing.detection import decode, restore
from preprocessing.export import export, verify
from preprocessing.geometry import check, propose, render, single_image, square
from preprocessing.inventory import groups, panel, scan
from preprocessing.review import Review, proposal_plan
from preprocessing.work import fingerprint, inventory

CFG = yaml.safe_load(Path("preprocessing/config.yaml").read_text())


def detections(n=1):
    return {
        name: {"hits": [{"score": 0.9, "box": [20, 20, 60, 60]} for _ in range(n)]}
        for name in ("scrfd", "retina", "haar")
    }


@pytest.fixture
def sample(tmp_path):
    root, out = tmp_path / "raw", tmp_path / "v5"
    records = []
    for i in range(1, 5):
        folder = root / str(i)
        folder.mkdir(parents=True)
        for a in ANGLES:
            img = folder / f"image{a}.png"
            Image.new("RGB", (100, 90), (i * 30, a, 10)).save(img)
            records.append(
                {
                    "subject_id": str(i),
                    "angle": a,
                    "source_path": img.relative_to(root).as_posix(),
                    "sha256": digest(img),
                }
            )
    split = tmp_path / "manifest.csv"
    save_csv(split, assign(records, [2, 1, 1], 42))
    scan(root, split, out)
    return root, out, split


def planned(sample, kind="full"):
    _, out, _ = sample
    rows = inventory(out)
    for r in rows:
        r["detections"] = detections()
    for group in groups(rows).values():
        propose(group, CFG)
    return proposal_plan(out, kind, rows, CFG, {}, False)


def test_panel_and_order(sample):
    rows = inventory(sample[1])
    assert len(groups(rows)) == 4
    selected = panel(rows, 1)
    assert [r["angle"] for r in selected] == list(ANGLES)
    assert all(r["split"] == "train" for r in selected)


@pytest.mark.parametrize("kind", ["missing", "duplicate", "corrupt", "leak", "changed"])
def test_bad_input(sample, kind):
    root, out, split = sample
    file = root / "1/image75.png"
    if kind == "missing":
        file.unlink()
    if kind == "duplicate":
        (root / "1/75.png").write_bytes(file.read_bytes())
    if kind == "corrupt":
        file.write_bytes(b"broken")
    if kind == "leak":
        rows = read_csv(split)
        rows[0]["split"] = "other"
        save_csv(split, rows)
    if kind == "changed":
        Image.new("RGB", (80, 80)).save(file)
    with pytest.raises(ValueError):
        scan(root, split, out)


def test_coordinates_and_priors():
    np.testing.assert_allclose(
        restore(np.array([[20, 40, 200, 400]]), 320, 240, (640, 480)), [[10, 20, 100, 200]]
    )
    out = [np.zeros((1, 42, n)) for n in (4, 2)]
    boxes, _ = decode("retina", out, 32)
    np.testing.assert_allclose(
        (boxes[:, 2] - boxes[:, 0])[[0, 1, 32, 33, 40, 41]], [16, 32, 64, 128, 256, 512]
    )
    heads = [np.ones((n, 1)) for n in (32, 8, 2)]
    b, _ = decode("scrfd", heads + [np.ones((n, 4)) for n in (32, 8, 2)], 32)
    np.testing.assert_allclose(b[2], [0, -8, 16, 8])


def test_transform():
    im = Image.new("RGB", (100, 80), (220, 100, 4))
    assert square([0, 0, 40, 30], im.size, 0, CFG) == [0, 0, 62]
    assert check([-10, -5, 100], im.size) == [10, 5, 0, 15]
    c = render(im, [-10, -5, 100], CFG)
    assert c.getpixel((0, 0)) == (114,) * 3 and c.getpixel((100, 100)) == (220, 100, 4)
    assert c.tobytes() == single_image(im, 75, CFG, manual=[-10, -5, 100]).tobytes()
    assert single_image(im.convert("L"), 15, CFG, lambda _: detections()).mode == "RGB"
    with pytest.raises(ValueError):
        single_image(im, 60, CFG, lambda _: detections(2))
    with pytest.raises(ValueError):
        render(im, [100, 200, 10], CFG)
    im = Image.new("RGB", (512, 512))
    for x in range(256):
        im.paste((255, 0, 0), (0, x, 256, x + 1))
    result = render(im, [0, 0, 512], CFG)
    assert result.getbbox() == (0, 0, 128, 128)


def test_unresolved_and_ambiguity(sample):
    rows = next(iter(groups(inventory(sample[1])).values()))
    for r in rows:
        r["detections"] = detections(0)
    propose(rows, CFG)
    assert all(r["crop"] is None for r in rows)
    rows[1]["detections"] = detections()
    rows[4]["detections"] = detections(2)
    propose(rows, CFG)
    assert "multiple" in rows[4]["flags"] and "tentative" in rows[5]["flags"]
    assert rows[0]["crop"] is None


def test_review_gate(sample):
    root, out, _ = sample
    review = planned(sample)
    with pytest.raises(ValueError, match="Unapproved"):
        verify(root, out, review, True)
    review.update("1", 0, "approve")
    review.update("1", 0, "edit", [4, 5, 60])
    replay = Review(out / "full")
    row = replay.groups["1"][0]
    assert row["crop"] == [4, 5, 60] and row["approved"] is None and row["status"] == "pending"
    replay.update("1", 0, "candidate", ["retina", 0])
    assert replay.groups["1"][0]["selection"] == "retina 1"
    replay.update("1", 0, "reset")
    assert not replay.groups["1"][0]["manual"]
    with pytest.raises(ValueError):
        replay.update("1", 0, "exclude", " ")
    with pytest.raises(ValueError, match="Pilot"):
        verify(root, out, planned(sample, "pilot"), True)


def approved(sample):
    review = planned(sample)
    for sid in review.groups:
        review.update(sid, None, "approve")
    return Review(review.folder)


def test_exclude(sample):
    root, out, _ = sample
    review = approved(sample)
    sid = next(r["subject_id"] for r in review.rows() if r["split"] == "train")
    review.update(sid, 4, "exclude", "unusable")
    rows, summary = verify(root, out, review, True)
    assert len(rows) == 18 and summary["lost_adjacent_pairs"] == 5
    assert all(r["subject_id"] != sid for r in rows)


def test_export_and_portable_contract(sample):
    root, out, split = sample
    review = approved(sample)

    def release(version):
        return export(root, out, review, out, version, fingerprint(review.rows()))

    folder = release("v5")
    with pytest.raises(ValueError, match="existing"):
        release("v5")
    cfg = {"counts": [2, 1, 1], "fixture": False, "size": 256, "seed": 42}
    manifest = verify_portable(folder, cfg, digest(folder / "manifest.csv"))
    rows = read_csv(manifest)
    assert [r["split"] for r in rows] == [r["split"] for r in read_csv(split)]
    assert [r["crop_hash"] for r in rows] == [
        r["crop_hash"] for r in read_csv(release("v6") / "manifest.csv")
    ]
    review.update("1", 0, "flag", "unresolved")
    with pytest.raises(ValueError, match="Unapproved"):
        release("v7")


def test_existing_loader(sample):
    from mstg.loading import Pairs

    root, out, _ = sample
    review = approved(sample)
    folder = export(root, out, review, out, "v5", fingerprint(review.rows()))
    ds = Pairs(folder / "manifest.csv", "train", 42)
    assert ds.lengths == [1, 2, 3, 4, 5] * 2
    np.testing.assert_allclose(
        ds[4]["targets"][:, 1, 0, 0].numpy(), np.array([60, 45, 30, 15, 0]) / 127.5 - 1, atol=1e-6
    )


def test_exif_and_cache(sample):
    from preprocessing.inventory import rgb
    from preprocessing.work import detect_rows

    root, out, _ = sample
    im = Image.new("RGB", (80, 40), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6
    im.save(out / "portrait.jpg", exif=exif)
    assert rgb(out / "portrait.jpg").size == (40, 80)

    class Fake:
        identity = "synthetic"
        cfg = CFG
        calls = 0

        def __call__(self, im):
            self.calls += 1
            return detections()

    model = Fake()
    for _ in range(2):
        detect_rows(root, out, inventory(out)[:1], model)
    assert model.calls == 1


def test_require_target_and_replay(sample):
    root, out, _ = sample
    rows = inventory(out)
    for r in rows:
        r["detections"] = detections(2 if r["angle"] == 75 else 1)
    for g in groups(rows).values():
        propose(g, CFG)
    review = proposal_plan(out, "full", rows, CFG, {}, False)
    with pytest.raises(ValueError, match="target"):
        review.update("1", None, "approve")
    assert not review.log.exists()
    review.update("1", 5, "candidate", ["scrfd", 1])
    review.update("1", None, "approve")
    assert Review(out / "full").groups["1"][5]["status"] == "approved"
    (root / "1/image0.png").write_bytes(b"stale")
    with pytest.raises(ValueError, match="Changed source"):
        verify(root, out, review)


def test_owner_gate(sample, monkeypatch):
    import sys

    from preprocessing.__main__ import main

    root, out, _ = sample
    planned(sample, "pilot")
    monkeypatch.setattr(
        sys, "argv", ["preprocessing", "prepare", "--root", str(root), "--out", str(out)]
    )
    with pytest.raises(SystemExit):
        main()
    assert not (out / "full").exists()


def test_cli_synthetic_release(sample, monkeypatch):
    import sys

    from preprocessing import __main__ as cli

    root, out, _ = sample

    class Stub:
        def __init__(self, cfg, device):
            self.identity = ["synthetic"]
            self.cfg = cfg

        def __call__(self, image):
            return {
                name: {**record, "initial": 1, "ms": 0} for name, record in detections().items()
            }

    monkeypatch.setattr(cli, "Detectors", Stub)

    def run(command, *args):
        monkeypatch.setattr(
            sys, "argv", ["preprocessing", command, "--root", str(root), "--out", str(out), *args]
        )
        cli.main()

    run("pilot", "--count", "1")
    pilot = Review(out / "pilot")
    assert (out / "contact_sheets/01.png").exists()
    run("prepare", "--owner-approved-pilot", pilot.key)
    full = Review(out / "full")
    with pytest.raises(ValueError, match="Unapproved"):
        run("validate", "--full")
    for sid in full.groups:
        full.update(sid, None, "approve")
    run("prepare", "--owner-approved-pilot", pilot.key, "--resume")
    run("validate", "--full")
    run("export", "--approved-review", fingerprint(full.rows()), "--destination", str(out))
    assert len(read_csv(out / "TFD_processed_v5_1/manifest.csv")) == 24
