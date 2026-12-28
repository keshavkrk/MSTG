"""Synthetic regression checks for the opt-in V5.1 geometry and review gates."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from mstg.data import ANGLES, read_csv
from preprocessing.compare import measure, run
from preprocessing.export import export, verify
from preprocessing.geometry import (
    check,
    independent,
    propose,
    render,
    single_image,
    square,
)
from preprocessing.inventory import groups
from preprocessing.review import Review, proposal_plan
from preprocessing.tests.test_pipeline_v5 import CFG as V5
from preprocessing.work import fingerprint, inventory

pytest_plugins = ["preprocessing.tests.test_pipeline_v5"]

CFG = yaml.safe_load(Path("preprocessing/config_v5_1.yaml").read_text())
TIGHT = dict(CFG, framing="tight")


def hits(box, score=0.95, other=None):
    return {
        name: {"hits": [{"box": value, "score": score}] if value else []}
        for name, value in (("scrfd", box), ("retina", other or box), ("haar", None))
    }


def subject(box=(210, 140, 350, 320)):
    return [{"width": 640, "height": 480, "angle": a, "detections": hits(box)} for a in ANGLES]


def assert_covered(crop, box):
    x, y, s = crop
    l, t, r, b = box
    assert x <= l < r <= x + s and y <= t < b <= y + s


@pytest.mark.parametrize("angle", ANGLES)
def test_face_and_paired_extent(angle):
    box = (180.2, 133.2, 333.8, 306.7)
    other = (178.1, 146.4, 333, 322.5)
    rows = subject(box)
    r = rows[angle // 15]
    r["detections"] = hits(box, other=other)
    propose(rows, CFG)
    assert_covered(r["crop"], box)
    assert_covered(r["crop"], other)
    assert r["crop"][2] < square(box, (640, 480), angle, V5)[2]
    assert not r["unresolved"] and not any(r["padding"])
    assert r["crop"][1] > 30  # A hypothetical crown at y=30 can be trimmed.
    assert ("extreme" in r["info"]) == (angle >= 60)
    assert "extreme" not in r["warnings"]


def test_foreshortening_and_patch_safeguard():
    rows = subject()
    rows[-1]["detections"] = hits([270, 140, 301, 164])
    propose(rows, CFG)
    r = rows[-1]
    assert r["crop"][2] >= r["reference"] == 180
    assert r["unresolved"] and "patch_risk" in r["warnings"] and r["single"] is None
    box = [180, 140, 304, 246]
    no_ref = square(box, (640, 480), 75, CFG)
    guided = square(box, (640, 480), 75, CFG, 180)
    assert no_ref[2] < guided[2] < 1.25 * 180
    assert_covered(guided, box)
    assert guided == square(box, (640, 480), 75, CFG, 180)


def test_boundary_reduction_and_source_vs_crop():
    rows = subject((210, 0, 370, 197))
    propose(rows, CFG)
    r = rows[2]
    assert r["crop"][1] == 0 and r["crop"][2] < r["layout"]["initial"][2]
    assert "boundary_reduce" in r["layout"]["adjustments"]
    assert "source_edge" in r["warnings"] and "source_margin" in r["warnings"]
    assert "clipping_risk" not in r["warnings"] and not r["annotations"]
    assert r["single"] is None and not r["unresolved"]
    assert_covered(r["crop"], r["hit"]["box"])
    assert not any(r["padding"])


def test_only_unavoidable_padding_and_color():
    im = Image.new("RGB", (180, 100), (220, 80, 8))
    box = (30, 3, 140, 96)
    crop = square(box, im.size, 30, CFG)
    pad = check(crop, im.size)
    assert crop[2] == 110 and sum(pad) == 10 and not pad[0] and not pad[2]
    assert_covered(crop, box)
    output = render(im, crop, CFG)
    assert output.size == (256, 256) and output.mode == "RGB"
    assert output.getpixel((128, 128)) == (220, 80, 8)
    assert output.getpixel((128, 0 if pad[1] else 255)) == (114, 114, 114)
    assert single_image(im, 30, CFG, manual=crop).tobytes() == output.tobytes()
    with pytest.raises(ValueError, match="padding"):
        single_image(im, 30, CFG, lambda _: hits(box))


def test_independent_and_reference_differences():
    im = Image.fromarray(np.random.default_rng(12).integers(0, 256, (480, 640, 3), dtype=np.uint8))
    group = subject()
    group[-1]["detections"] = hits([180, 140, 304, 246])
    propose(group, CFG)
    for row in group:
        frame = render(im, row["crop"], CFG)
        _, alone, tile = measure(row, group, CFG, im, frame)
        assert alone["state"] == "automatic"
        assert alone["pixel_equal"] == (row["angle"] != 75)
        assert alone["reference_effect"] == (row["angle"] == 75)
        assert tile.tobytes() == render(im, row["single"], CFG).tobytes()
    with pytest.raises(ValueError, match="angle"):
        single_image(im, None, CFG, manual=[30, 40, 100])


def test_reviewable_and_ambiguous_are_distinct():
    rows = subject()
    row = rows[-1]
    data = row["detections"]
    data["retina"]["hits"].append({"box": [30, 40, 400, 451], "score": 0.55})
    propose(rows, CFG)
    assert row["crop"] and not row["selection"] and row["unresolved"]
    assert "tentative" in row["warnings"]
    assert independent(data, (640, 480), 75, CFG)[0] is None
    low = hits([150, 120, 300, 260], 0.55)
    crop, reasons = independent(low, (640, 480), 75, CFG)
    assert crop and reasons == ["low_confidence"]
    assert independent(hits(None), (640, 480), 75, CFG) == (None, ["no_detection"])


def make_plan(sample, kind="full"):
    _, out, _ = sample
    rows = inventory(out)
    for r in rows:
        r["detections"] = hits([20, 20, 60, 60])
    for group in groups(rows).values():
        propose(group, CFG)
    return proposal_plan(out, kind, rows, CFG, {}, False)


def test_notes_edits_replay_and_approval(sample):
    review = make_plan(sample)
    review.update("1", 0, "annotate", "source_clipping")
    review.update("1", 0, "annotate", "intentional_trim")
    review.update("1", 0, "approve")
    assert review.groups["1"][0]["status"] == "approved"
    review.update("1", 0, "edit", [15, 18, 55])
    review = Review(review.folder)
    r = review.groups["1"][0]
    assert r["crop"] == [15, 18, 55] and r["status"] == "pending" and r["approved"] is None
    assert r["info"] == ["source_clipping"]
    for tag in ("crop_loss", "wrong_target"):
        review.update("1", 0, "annotate", tag)
        with pytest.raises(ValueError, match="Correct"):
            review.update("1", 0, "approve")
        review.update("1", 0, "annotate", tag)
    review.update("1", 0, "edit", [35, 10, 42])
    assert "clipping_risk" in review.groups["1"][0]["warnings"]
    review.update("1", 0, "flag", "check chin")
    assert Review(review.folder).groups["1"][0]["unresolved"]


def test_v51_synthetic_loader_and_regeneration(sample):
    from mstg.loading import Pairs

    root, out, _ = sample
    review = make_plan(sample)
    with pytest.raises(ValueError, match="Unapproved"):
        verify(root, out, review, True)
    for sid in review.groups:
        review.update(sid, None, "approve")
    folders = [
        export(root, out, review, out, v, fingerprint(review.rows())) for v in ("v51", "v52")
    ]
    data = Pairs(folders[0] / "manifest.csv", "train", 42)
    assert data.lengths == [1, 2, 3, 4, 5] * 2
    np.testing.assert_allclose(
        data[4]["targets"][:, 1, 0, 0].numpy(), np.array([60, 45, 30, 15, 0]) / 127.5 - 1, atol=1e-6
    )
    a, b = ([r["crop_hash"] for r in read_csv(f / "manifest.csv")] for f in folders)
    assert len(a) == 24 and a == b


def test_compare_protects_prior_work(sample):
    root, out, _ = sample
    for folder in (root, out, out / "pilot"):
        with pytest.raises(ValueError, match="fresh"):
            run(root, out, folder, CFG)
    review = make_plan(sample, "pilot")
    with pytest.raises(ValueError, match="Pilot"):
        verify(root, out, review, True)


def test_control_and_b_have_distinct_geometry():
    box = [230, 190, 386, 310]
    assert square(box, (640, 480), 75, TIGHT)[2] == 195
    assert square(box, (640, 480), 75, V5)[2] == 326
    assert square(box, (640, 480), 75, CFG)[2] == 206
