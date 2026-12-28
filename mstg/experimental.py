"""Isolated owner-risk release for the original 472-subject V5.1 snapshot."""

import json
from collections import Counter
from copy import deepcopy

from preprocessing.certification import RiskReview
from preprocessing.geometry import check
from preprocessing.production import evidence
from preprocessing.risk import AUTO, EXCLUDED, HUMAN, REVIEW
from preprocessing.work import fingerprint, read

from .data import digest, read_csv

NAME = "TFD_processed_v5_1_experimental"
AUTH = "162acbc585a47c65e8184ffec0f04d00a4931e5b6626957c90c3bea09ddf8615"
RISK = "owner-risk-accepted"
CONFIRMED = "owner-confirmed-experimental"
COUNTS = {RISK: 678, CONFIRMED: 13, AUTO: 2004, HUMAN: 137}


def decisions(authorization, confirmation):
    if fingerprint(authorization) != AUTH or confirmation.get("authorization") != AUTH:
        raise ValueError("Unrecognized experimental authorization")
    proposals = authorization["proposals"]
    if (
        not confirmation.get("statement")
        or confirmation.get("sheet") != authorization["sheet"]
        or confirmation.get("confirmed") != [p["id"] for p in proposals]
        or confirmation.get("reversed") != [p["id"] for p in proposals if p["id"].startswith("E")]
    ):
        raise ValueError("All 13 critical decisions and six explicit reversals are required")
    return {p["sha256"]: p for p in proposals}


def derive(review, folder):
    auth = read(folder / "authorization.json")
    confirm = read(folder / "confirmation.json")
    critical = decisions(auth, confirm)
    if auth["snapshot"] != fingerprint([review.proof(), review.rows()]):
        raise ValueError("The authorized candidate snapshot has changed")
    rows = deepcopy(review.rows())
    for r in rows:
        r["prior_status"] = r["status"]
        if r["status"] == EXCLUDED or not r["crop"]:
            p = critical.pop(r["sha256"])
            if p["crop"] != r["qc"]["suggested"] or p["angle"] != r["angle"]:
                raise ValueError("Critical square differs from the confirmed sheet")
            r.update(crop=p["crop"], status=CONFIRMED, decision_id=p["id"])
        elif r["status"] == REVIEW:
            r["status"] = RISK
        check(r["crop"], (r["width"], r["height"]))
    if critical or Counter(r["status"] for r in rows) != COUNTS:
        raise ValueError("Experimental coverage mismatch")
    proof = evidence(review, rows, 0)
    proof.update(
        status="experimental",
        authorization=AUTH,
        confirmation=fingerprint(confirm),
        states=COUNTS,
        certified=False,
    )
    return rows, proof


def record(r, proof, checksum):
    sid, a = r["subject_id"], r["angle"]
    return {
        k: str(v)
        for k, v in {
            "subject_id": sid,
            "angle": a,
            "split": r["split"],
            "seed": r["seed"],
            "source_path": r["source_path"],
            "sha256": r["sha256"],
            "image_path": f"crops/{sid}/{a}.png",
            "crop_hash": checksum,
            "crop": json.dumps(r["crop"]),
            "status": r["status"],
            "action": r["status"],
            "prior_status": r["prior_status"],
            "decision_id": r.get("decision_id", ""),
            "original_reason": r["reason"],
            "risks": json.dumps(r["qc"]["reasons"]),
            "release_key": fingerprint(proof),
        }.items()
    }


def splits(rows):
    return [
        {k: str(r[k]) for k in ("subject_id", "split", "seed")} for r in rows if r["angle"] == 0
    ]


def verify(folder, proof, sha):
    from preprocessing.production import production

    review = RiskReview(folder, released=True)
    rows, expected = derive(review, folder)
    if (
        proof != dict(expected, manifest=sha)
        or read(folder / "config.json") != production()
        or read_csv(folder / "splits.csv") != splits(rows)
    ):
        raise ValueError("Experimental metadata mismatch")
    for m, r in zip(read_csv(folder / "manifest.csv"), rows, strict=True):
        if m != record(r, expected, m["crop_hash"]):
            raise ValueError("Experimental manifest or decision mismatch")
    if digest(folder / "manifest.csv") != sha:
        raise ValueError("Experimental manifest changed")
