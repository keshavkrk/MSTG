"""Read-only production release checks shared by CLI and programmatic callers."""

import argparse
import json
from pathlib import Path

from preprocessing.certification import IMPORT, PILOT, PILOT_LOG, PLAN, RiskReview, accepted
from preprocessing.production import (
    CONFIG,
    GEOMETRY,
    SOURCE,
    VERSION,
    action,
    evidence,
    production,
    revision,
)
from preprocessing.review import Review
from preprocessing.risk import AUTO, HUMAN, POLICY
from preprocessing.work import fingerprint, read

from .config import load
from .data import digest, read_csv
from .profiles import texture_mode, verify_portable

COUNTS = [378, 47, 47]
DATA = Path("outputs/TFD_processed_v5_1")


def identity(cfg, sha):
    """Validate the configuration and the provenance embedded in a checkpoint."""
    texture_mode(cfg)
    proof = cfg.get("release", {})
    if (
        cfg["counts"] != COUNTS
        or cfg["seed"] != 42
        or cfg["size"] != 256
        or cfg.get("official")
        or cfg["smoke"]
        or cfg["fixture"]
        or cfg.get("fgdb", "equation5") != "equation5"
        or cfg["model"] != load(Path(__file__).parents[1] / "configs/base.yaml")["model"]
    ):
        raise ValueError("Expected production qco_v1 model and original V5.1 profile")
    expected = {
        "manifest": sha,
        "version": "V5.1",
        "geometry": "C",
        "geometry_sha256": GEOMETRY,
        "source": SOURCE,
        "status": "experimental" if cfg.get("experimental_release") else "certified",
        "code": revision(CONFIG.parent),
        "format": "256x256 RGB PNG",
        "detectors": production()["models"],
        "excluded": 0,
        "retained": sum(COUNTS),
    }
    if (
        not sha
        or cfg.get("approved_manifest") != sha
        or any(proof.get(k) != v for k, v in expected.items())
        or any(
            not proof.get(k)
            for k in ("review", "plan", "log", "pilot", "provider", "inventory", "splits")
        )
    ):
        raise ValueError("Missing or incompatible certified V5.1 Configuration C provenance")
    if cfg.get("experimental_release"):
        from .experimental import AUTH
        from .experimental import COUNTS as STATES

        if (
            proof.get("authorization") != AUTH
            or proof.get("certified") is not False
            or not proof.get("confirmation")
            or proof.get("states") != STATES
            or proof["plan"] != PLAN
            or proof["log"] != IMPORT
            or proof["pilot"] != PILOT
        ):
            raise ValueError("Missing experimental authorization evidence")
        return
    if sum(COUNTS) == 472:
        qc = proof.get("quality_control", {})
        states = qc.get("states", {})
        if (
            qc.get("policy") != POLICY
            or qc.get("pilot_log") != PILOT_LOG
            or proof["plan"] != PLAN
            or proof["log"] != IMPORT
            or proof["pilot"] != PILOT
            or not qc.get("owner_log")
            or not qc.get("owner_chain")
            or set(states) - {AUTO, HUMAN}
            or sum(states.values()) != 6 * sum(COUNTS)
            or states.get(HUMAN, 0) < 144
        ):
            raise ValueError("Missing or incompatible risk certification provenance")


def checkpoint(state, cfg=None):
    saved = state["config"]
    if cfg is not None and saved["fixture"] != cfg["fixture"]:
        raise ValueError("Fixture and production checkpoint mismatch")
    if not saved["fixture"]:
        identity(saved, state["manifest"])
        if cfg is not None and saved["release"] != cfg.get("release"):
            raise ValueError("Checkpoint dataset provenance differs")


def preflight(cfg, manifest, phase, initialization):
    if cfg["fixture"]:
        if cfg["counts"] != [6, 1, 1]:
            raise ValueError("Invalid fixture profile")
        print("Restricted fixture", phase, cfg["model"]["mode"])
        return
    production()
    folder = manifest.parent
    sha = cfg.get("approved_manifest")
    print(
        json.dumps(
            {
                "source_revision": revision(Path(__file__).parent),
                "model": cfg["model"],
                "fstmm": cfg["model"]["mode"],
                "fgdb": cfg.get("fgdb", "equation5"),
                "preprocessing": "V5.1",
                "geometry": "C",
                "geometry_sha256": GEOMETRY,
                "data": str(folder.resolve()),
                "expected_manifest": sha,
                "phase": phase,
                "initialization": str(initialization),
                "counts": cfg["counts"],
                "approval": "checking",
            }
        ),
        flush=True,
    )
    if manifest != folder / "manifest.csv" or not (folder / "release.json").is_file():
        raise ValueError(
            "Certified V5.1 release required. Candidates and historical data are blocked"
        )
    proof = read(folder / "release.json")
    identity(dict(cfg, release=proof), sha)
    if digest(manifest) != sha or (folder / "manifest.sha256").read_text().strip() != sha:
        raise ValueError("Manifest fingerprint mismatch")
    if cfg.get("experimental_release"):
        from .experimental import verify

        verify(folder, proof, sha)
        verify_portable(folder, dict(cfg, release=proof), sha)
        cfg["release"] = proof
        print("EXPERIMENTAL V5.1 C | owner risk accepted | uncertified |", sha, flush=True)
        return
    risk = "quality_control" in proof
    reviewed = (RiskReview if risk else Review)(folder, released=True)
    rows = reviewed.rows()
    if risk:
        if any(not accepted(r) or r.get("framing") != "adaptive" for r in rows):
            raise ValueError("Outstanding risk review")
    elif any(
        r["status"] != "approved"
        or not r["crop"]
        or r["approved"] != r["crop"]
        or r.get("unresolved")
        or r.get("framing") != "adaptive"
        for r in rows
    ):
        raise ValueError("Unapproved crop or excluded subject. Stop for profile review")
    expected = evidence(reviewed, rows, 0)
    splits = [
        {"subject_id": r["subject_id"], "split": r["split"], "seed": str(r["seed"])}
        for r in rows
        if r["angle"] == 0
    ]
    if read_csv(folder / "splits.csv") != splits:
        raise ValueError("Release split table differs from review")
    approval = read(folder / "approval.json")
    if (
        proof != dict(expected, manifest=sha)
        or read(folder / "config.json") != production()
        or approval.get("manifest") != sha
        or any(approval.get(k) != expected[k] for k in ("plan", "review", "log"))
        or approval.get("dataset_fingerprint") != fingerprint([sha, reviewed.cfg, VERSION])
    ):
        raise ValueError("Release approval or fingerprint mismatch")
    key = fingerprint(expected)
    for row, r in zip(read_csv(manifest), rows, strict=True):
        if (
            row.get("release_key") != key
            or row["version"] != VERSION
            or row["config_version"] != reviewed.cfg["version"]
            or row["status"] != r["status"]
            or row["action"] != action(r)
            or (risk and json.loads(row["qc"]) != r["qc"])
            or any(
                row[k] != str(r[k])
                for k in ("subject_id", "angle", "source_path", "sha256", "split", "seed")
            )
            or json.loads(row["crop"]) != r["crop"]
            or (json.loads(row["approved"]) if row["approved"] else None) != r["approved"]
            or [int(row[k]) for k in ("x", "y", "side")] != r["crop"]
        ):
            raise ValueError("Manifest differs from approved V5.1 review")
    verify_portable(folder, dict(cfg, release=proof), sha)
    cfg["release"] = proof
    print("Certified V5.1 C | manifest", sha, "| train/val/test", *cfg["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--config", type=Path, default=Path("configs/available472.yaml"))
    parser.add_argument("--approved-manifest", required=True)
    parser.add_argument("--name", default="single")
    args = parser.parse_args()
    cfg = load(args.config)
    if cfg["fixture"] or args.name not in cfg["phases"]:
        parser.error("Expected a production phase")
    cfg["approved_manifest"] = args.approved_manifest.lower()
    preflight(cfg, args.data / "manifest.csv", args.name, "fresh")
    from .loading import Pairs

    for split, count in zip(("train", "val", "test"), cfg["counts"], strict=True):
        pairs = Pairs(args.data / "manifest.csv", split, cfg["seed"])
        if len(pairs) != 5 * count or tuple(pairs[pairs.lengths.index(5)]["targets"].shape) != (
            5,
            3,
            256,
            256,
        ):
            raise ValueError("Invalid progressive targets")
        print(split, len(pairs), "sequences")
