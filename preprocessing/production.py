"""Frozen pilot identity and portable release evidence. No detector runtime required."""

import hashlib
from pathlib import Path

import yaml

from mstg.data import digest

from .work import fingerprint

CONFIG = Path(__file__).with_name("config_v5_1.yaml")
GEOMETRY = "69e0fb7a4075cb0a614e34a375aae0d332e266545aeae691c1050d008b6afed5"
SOURCE = "6391e4bbf55042fdc426e5ae89dd30e001c8d466d4fea69af35d34fa78a0247e"
VERSION = "v5_1"
GEOMETRY_CODE = "012b44092fd08a78db10fb4340aa2dc0ab2109dfd94deb3de441a629d4cc4756"


def production():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
    source = CONFIG.with_name("geometry.py").read_text(encoding="utf8")
    if fingerprint(cfg) != GEOMETRY or hashlib.sha256(source.encode()).hexdigest() != GEOMETRY_CODE:
        raise ValueError("Configuration C changed since owner selection")
    return cfg


def revision(folder):
    files = sorted(folder.glob("*.py"))
    return fingerprint(
        {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}
    )


def source_key(rows):
    return fingerprint(
        sorted((r["subject_id"], int(r["angle"]), r["sha256"], r["split"]) for r in rows)
    )


def evidence(review, rows, excluded):
    signature = review.plan["signature"]
    if review.cfg != production() or review.plan["kind"] != "full":
        raise ValueError("Expected full V5.1 Configuration C review")
    if signature.get("config") != review.cfg or not signature.get("approved_pilot"):
        raise ValueError("Missing pilot authorization or configuration mismatch")
    proof = {
        "version": "V5.1",
        "geometry": "C",
        "geometry_sha256": GEOMETRY,
        "source": source_key(review.rows()),
        "inventory": signature["inventory"],
        "provider": signature["provider"],
        "detectors": review.cfg["models"],
        "format": "256x256 RGB PNG",
        "review": fingerprint(review.rows()),
        "plan": review.key,
        "log": digest(review.log),
        "pilot": signature["approved_pilot"],
        "retained": len(rows) // 6,
        "excluded": excluded,
        "splits": fingerprint(
            sorted((r["subject_id"], r["split"]) for r in rows if int(r["angle"]) == 0)
        ),
        "code": revision(CONFIG.parent),
        "status": "certified",
    }
    if hasattr(review, "proof"):
        proof["quality_control"] = review.proof()
    return proof


def action(row):
    if row["status"] == "auto_validated":
        return "auto_validated"
    return "manual" if row["manual"] else "accept"
