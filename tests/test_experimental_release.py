"""Synthetic authorization checks only. No changes to real owner records."""

from pathlib import Path

import pytest

from mstg import experimental as exp
from mstg.config import load
from mstg.production import identity
from preprocessing.work import fingerprint


def test_critical_decisions_are_not_covered_by_blanket_risk(monkeypatch):
    ids = [f"E{i + 1}" for i in range(6)] + [f"F{i + 1}" for i in range(7)]
    auth = {"sheet": "fixture", "proposals": [{"id": k, "sha256": "fake" + k} for k in ids]}
    monkeypatch.setattr(exp, "AUTH", fingerprint(auth))
    record = {
        "authorization": exp.AUTH,
        "sheet": "fixture",
        "statement": "synthetic",
        "confirmed": ids,
        "reversed": ids[:6],
    }
    assert len(exp.decisions(auth, record)) == 13
    for changes in [
        {"sheet": "other"},
        {"statement": ""},
        {"reversed": []},
        {"confirmed": ids[:-1]},
    ]:
        with pytest.raises(ValueError):
            exp.decisions(auth, dict(record, **changes))
    with pytest.raises(ValueError):
        exp.decisions(dict(auth, sheet="changed"), record)


def test_experimental_opt_in_requires_separate_evidence():
    strict = load(Path("configs/available472.yaml"))
    cfg = load(Path("configs/experimental472.yaml"))
    assert not strict.get("experimental_release") and cfg["experimental_release"]
    assert cfg["model"] == strict["model"] and cfg["model"]["mode"] == "qco_v1"
    assert cfg["counts"] == [378, 47, 47] and sum(exp.COUNTS.values()) == 2832
    for c in (strict, cfg):
        with pytest.raises(ValueError):
            identity(dict(c, release={"status": "experimental"}, approved_manifest="a"), "a")
