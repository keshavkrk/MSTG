"""All release artifacts here live in pytest's synthetic four-subject directory."""

import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

from mstg import production as gate
from mstg.config import load
from mstg.data import digest, read_csv, save_csv
from mstg.inference import crop
from mstg.profiles import verify_portable
from mstg.training import train
from preprocessing.__main__ import main
from preprocessing.export import export
from preprocessing.geometry import propose, render
from preprocessing.inventory import groups
from preprocessing.production import CONFIG, GEOMETRY, production, source_key
from preprocessing.review import proposal_plan
from preprocessing.work import fingerprint, inventory, read, write

pytest_plugins = ["preprocessing.tests.test_pipeline_v5"]


def test_default_and_explicit(monkeypatch, capsys, sample):
    root, out, _ = sample
    cfg = production()
    assert fingerprint(dict(reversed(list(cfg.items())))) == GEOMETRY
    for extra in ([], ["--config", str(CONFIG)]):
        monkeypatch.setattr(
            sys,
            "argv",
            ["preprocessing", "validate", "--root", str(root), "--out", str(out), *extra],
        )
        with pytest.raises(FileNotFoundError):
            main()
        assert GEOMETRY in capsys.readouterr().out
    monkeypatch.setattr(
        sys,
        "argv",
        ["preprocessing", "pilot", "--root", str(root), "--config", "preprocessing/config.yaml"],
    )
    with pytest.raises(SystemExit):
        main()
    assert yaml.safe_load(CONFIG.read_text()) == cfg


@pytest.fixture
def release(sample, monkeypatch):
    root, out, _ = sample
    cfg = production()
    rows = inventory(out)
    for r in rows:
        r["detections"] = {
            name: {"hits": [{"box": [20, 20, 65, 70], "score": 0.99}]}
            for name in ("scrfd", "retina", "haar")
        }
    for group in groups(rows).values():
        propose(group, cfg)
        expected = [r["crop"] for r in group]
        propose(group, yaml.safe_load(CONFIG.read_text()))
        assert [r["crop"] for r in group] == expected
    sig = {
        "approved_pilot": "synthetic",
        "config": cfg,
        "provider": ["fixture"],
        "inventory": digest(out / "inventory.csv"),
    }
    review = proposal_plan(out, "full", rows, cfg, sig, False)
    for sid in review.groups:
        review.update(sid, None, "approve")
    folder = export(root, out, review, out, "v5_1", fingerprint(review.rows()))
    monkeypatch.setattr(gate, "COUNTS", [2, 1, 1])
    monkeypatch.setattr(gate, "SOURCE", source_key(rows))
    m = folder / "manifest.csv"
    return dict(load(Path("configs/base.yaml")), counts=[2, 1, 1], approved_manifest=digest(m)), m


def test_certified_fixture_and_resume(release, capsys):
    cfg, m = release
    gate.preflight(cfg, m, "single", "fresh")
    message = capsys.readouterr().out
    assert all(x in message for x in (GEOMETRY, "qco_v1", "Certified", "single", digest(m)))
    state = {"config": cfg, "manifest": digest(m)}
    gate.checkpoint(state, cfg)
    with pytest.raises(ValueError, match="provenance"):
        gate.checkpoint(state, dict(cfg, release=dict(cfg["release"], review="other")))
    with pytest.raises(ValueError, match="provenance"):
        gate.checkpoint(dict(state, config=dict(cfg, release={})))
    with pytest.raises(ValueError, match="legacy"):
        gate.preflight(
            dict(cfg, model=dict(cfg["model"], mode="local_stats")), m, "single", "fresh"
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("geometry", "B"),
        ("geometry", "A"),
        ("geometry_sha256", "changed"),
        ("status", "pending"),
        ("manifest", "bad"),
        ("review", "bad"),
        ("source", "wrong"),
        ("excluded", 1),
    ],
)
def test_invalid_proof(release, field, value):
    cfg, m = release
    path = m.parent / "release.json"
    write(path, dict(read(path), **{field: value}))
    with pytest.raises(ValueError):
        gate.preflight(cfg, m, "single", "fresh")


@pytest.mark.parametrize("name", ["v3", "v4", "v5", "unapproved"])
def test_before_engine(tmp_path, name, monkeypatch):
    import mstg.training

    monkeypatch.setattr(mstg.training, "Engine", lambda *_: pytest.fail("constructed engine"))
    path = tmp_path / name / "manifest.csv"
    path.parent.mkdir()
    path.write_text("candidate")
    with pytest.raises(ValueError, match="Certified"):
        train(load(Path("configs/base.yaml")), "single", path, tmp_path, {})


@pytest.mark.parametrize("change", ["split", "missing", "hash"])
def test_bad_data(release, change):
    cfg, m = release
    rows = read_csv(m)
    if change == "split":
        rows[0]["split"] = "val" if rows[0]["split"] != "val" else "train"
    elif change == "missing":
        rows.pop()
    else:
        cfg["approved_manifest"] = "0" * 64
    if change != "hash":
        save_csv(m, rows)
        with pytest.raises(ValueError, match="Incomplete|leakage"):
            verify_portable(m.parent, cfg, digest(m))
    with pytest.raises(ValueError):
        gate.preflight(cfg, m, "baseline", "resume")


def test_prepared_and_manual():
    image = Image.new("RGB", (256, 256), "red")
    assert crop(image, 256, prepared=True).tobytes() == image.tobytes()
    box = [-9, 0, 200]
    assert crop(image, 256, box).tobytes() == render(image, box, production()).tobytes()
    for bad in (image.convert("L"), image.resize((128, 128))):
        with pytest.raises(ValueError):
            crop(bad, 256, prepared=True)
    with pytest.raises(ValueError):
        crop(image, 256)
    with pytest.raises(ValueError):
        crop(image, 256, box, True)


def test_all_research_profiles():
    for path in Path("configs").glob("*.yaml"):
        cfg = load(path)
        if not cfg["fixture"]:
            assert cfg["model"]["mode"] == "qco_v1" and cfg["counts"] == [378, 47, 47]
            assert cfg["size"] == 256 and all(
                "model" not in phase for phase in cfg["phases"].values()
            )


def test_geometry_change_revokes_selection(monkeypatch):
    import preprocessing.production as frozen

    monkeypatch.setattr(frozen, "GEOMETRY_CODE", "changed")
    with pytest.raises(ValueError, match="changed"):
        production()
