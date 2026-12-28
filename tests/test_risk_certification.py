"""Synthetic risk decisions, immutable replay and production rejection checks."""

from copy import deepcopy
from pathlib import Path

import pytest

from mstg import production as gate
from mstg.config import load
from mstg.data import digest, read_csv, save_csv
from preprocessing import certification as cert
from preprocessing.export import export
from preprocessing.geometry import propose
from preprocessing.inventory import groups
from preprocessing.production import production, source_key
from preprocessing.review import proposal_plan
from preprocessing.risk import AUTO, EXCLUDED, HUMAN, REVIEW, assess, calibration
from preprocessing.work import fingerprint, inventory

pytest_plugins = ["preprocessing.tests.test_pipeline_v5"]


def det(box, score=0.99):
    return {"box": box, "score": score}


def group_fixture():
    group = []
    for a in range(0, 76, 15):
        row = {
            "width": 640,
            "height": 480,
            "angle": a,
            "split": "train",
            "detections": {
                name: {"hits": [det([210, 175, 370, 355])]} for name in ("scrfd", "retina")
            },
        }
        group.append(row)
    propose(group, production())
    return group


OFFSETS = {f"{a}/{b}": [0, 0, 1] for a in range(0, 76, 15) for b in (15, 30)}


def test_low_score_pitch_and_source_edge():
    g = group_fixture()
    r = g[-1]
    r["detections"]["scrfd"]["hits"][0]["score"] = 0.53
    propose(g, production())
    q = assess(g, r, OFFSETS, production())
    assert not q["reasons"] and "low_confidence" in q["observations"]
    for n in ("scrfd", "retina"):
        g[0]["detections"][n]["hits"][0]["box"] = [210, 270, 370, 480]
    propose(g, production())
    q = assess(g, g[0], OFFSETS, production())
    assert "source_edge" in q["observations"] and "crop_cuts_box" not in q["reasons"]


@pytest.mark.parametrize(
    "problem", ["miss", "single", "cut", "weak", "disagree", "background", "anchor"]
)
def test_questionable_crops_block(problem):
    g = group_fixture()
    r = g[-1]
    a, b = [r["detections"][k]["hits"] for k in ("scrfd", "retina")]
    if problem == "miss":
        a.clear()
    if problem in ("single", "miss"):
        b.clear()
    if problem == "cut":
        r["proposal"] = [249, 200, 180]
    if problem == "weak":
        a[0]["score"] = b[0]["score"] = 0.6
    if problem == "disagree":
        b[0]["box"] = [40, 60, 160, 220]
    if problem == "background":
        r["proposal"] = [80, 50, 410]
    if problem == "anchor":
        g[1]["detections"]["scrfd"]["hits"][0]["box"] = [0, 0, 90, 90]
        g[2]["detections"]["scrfd"]["hits"].clear()
    assert assess(g, r, OFFSETS, production())["reasons"]


def test_multiple_identity_uses_two_anchors():
    g = group_fixture()
    r = g[0]
    for n in ("scrfd", "retina"):
        r["detections"][n]["hits"].insert(0, det([410, 5, 620, 270], 1))
    propose(g, production())
    q = assess(g, r, OFFSETS, production())
    assert q["target"] == [2, 2] and not q["reasons"] and not r["proposal"]
    r["detections"]["scrfd"]["hits"][0]["box"][0] = 370
    assert "ambiguous_target" in assess(g, r, OFFSETS, production())["reasons"]
    r["detections"]["scrfd"]["hits"][0]["box"][0] = 410
    g[1]["detections"]["scrfd"]["hits"].clear()
    assert "ambiguous_target" in assess(g, r, OFFSETS, production())["reasons"]
    for n in ("scrfd", "retina"):
        r["detections"][n]["hits"].append(det([200, 180, 360, 360]))
    assert assess(g, r, OFFSETS, production())["target"] is None


def test_no_calibration_on_heldout():
    g = group_fixture()
    g[0]["split"] = "test"
    with pytest.raises(ValueError, match="held-out"):
        calibration(type("Panel", (), {"groups": {"1": g}})())


def test_source_loss_is_separate_from_crop_loss():
    g = group_fixture()
    for n in ("scrfd", "retina"):
        g[0]["detections"][n]["hits"][0]["box"] = [200, 300, 390, 480]
    propose(g, production())
    q = assess(g, g[0], OFFSETS, production())
    assert "source_truncation" in q["reasons"]
    assert "crop_cuts_box" not in q["reasons"]


def test_no_detection_requires_specific_confirmation():
    r = dict(group_fixture()[0], status=REVIEW, subject_id="1", qc={}, flags=["no_detection"])
    d = decision(r, r["proposal"])
    with pytest.raises(ValueError, match="tentative"):
        cert.apply_owner(r, d)
    cert.apply_owner(r, dict(d, verified_fallback=True))
    assert cert.accepted(r) and r["status"] == HUMAN


def test_stratified_sample_reproducible():
    from preprocessing.quality import sample

    rows = []
    for i, r in enumerate(group_fixture()):
        for k in ("scrfd", "retina"):
            rows.append(
                dict(
                    r,
                    sha256=f"{k}-{i}",
                    status=AUTO,
                    detections={n: {"hits": [1] if k == n else []} for n in ("scrfd", "retina")},
                    qc={"reasons": [], "observations": ["low_confidence"]},
                )
            )
    assert len(sample(rows)) == 12
    assert sample(rows) == sample(rows)


def decision(row, crop):
    return {
        "subject": row["subject_id"],
        "angle": row["angle"],
        "before": fingerprint(row),
        "action": "confirm",
        "inspected": True,
        "crop": crop,
    }


def test_owner_confirmation_and_exclusion():
    r = dict(group_fixture()[0], status=EXCLUDED, subject_id="1", qc={})
    before = deepcopy(r)
    d = decision(r, [187, 151, 213])
    with pytest.raises(ValueError, match="reversal"):
        cert.apply_owner(r, d)
    assert r == before
    with pytest.raises(ValueError, match="Correct"):
        cert.apply_owner(r, dict(d, reverse_exclusion=True, crop=r["crop"]))
    cert.apply_owner(r, dict(d, reverse_exclusion=True))
    assert r["status"] == HUMAN and cert.accepted(r)
    with pytest.raises(ValueError, match="Stale"):
        cert.apply_owner(r, d)


def test_risk_export_and_replay(sample, monkeypatch):
    root, out, _ = sample
    cfg = production()
    rows = inventory(out)
    for r in rows:
        r["detections"] = {n: {"hits": [det([24, 17, 72, 74])]} for n in ("scrfd", "retina")}
    by_id = groups(rows)
    for g in by_id.values():
        propose(g, cfg)
    sid = next(iter(by_id))
    sig = {"config": cfg, "provider": ["fixture"], "inventory": digest(out / "inventory.csv")}
    pilot = proposal_plan(out, "pilot", by_id[sid], cfg, sig, False)
    pilot.update(sid, 0, "approve")
    base = proposal_plan(out, "full", rows, cfg, dict(sig, approved_pilot=pilot.key), False)
    base.log.touch()
    for name, value in {
        "PILOT": pilot.key,
        "PILOT_LOG": digest(pilot.log),
        "PLAN": base.key,
        "IMPORT": digest(base.log),
        "calibration": lambda _: OFFSETS,
        "profile": lambda _: None,
    }.items():
        monkeypatch.setattr(cert, name, value)
    monkeypatch.setattr(gate, "SOURCE", source_key(rows))
    monkeypatch.setattr(gate, "COUNTS", [2, 1, 1])
    rv = cert.RiskReview(out / "full")
    assert rv.rows()[0]["status"] == HUMAN
    assert any(r["status"] == AUTO and r["approved"] is None for r in rv.rows())
    with pytest.raises(ValueError, match="Outstanding"):
        export(root, out, rv, out, "v5_1", fingerprint(rv.rows()))
    todo = [decision(r, r["crop"]) for r in rv.rows() if r["status"] == REVIEW]
    with pytest.raises(ValueError, match="Duplicate"):
        rv.record(todo + todo)
    assert not rv.owner.exists()
    rv.record(todo)
    assert cert.RiskReview(out / "full").rows() == rv.rows()
    folder = export(root, out, rv, out, "v5_1", fingerprint(rv.rows()))
    manifest = folder / "manifest.csv"
    c = dict(load(Path("configs/base.yaml")), counts=[2, 1, 1], approved_manifest=digest(manifest))
    gate.preflight(c, manifest, "single", "fresh")
    assert any(r["status"] == AUTO and not r["approved"] for r in read_csv(manifest))
    import shutil

    second = export(root, out, rv, out / "again", "v5_1", fingerprint(rv.rows()))
    assert digest(second / "manifest.csv") == digest(manifest)
    data = read_csv(manifest)
    next(r for r in data if r["status"] == AUTO)["status"] = HUMAN
    save_csv(manifest, data)
    with pytest.raises(ValueError):
        gate.preflight(c, manifest, "single", "fresh")
    shutil.copyfile(second / "manifest.csv", manifest)
    (folder / "owner.jsonl").write_bytes(b"")
    with pytest.raises(ValueError):
        gate.preflight(c, manifest, "single", "fresh")
