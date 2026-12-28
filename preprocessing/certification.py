"""Replay the frozen production evidence and a separate owner-only correction log."""

import json
import shutil
from collections import Counter
from copy import deepcopy
from datetime import UTC, datetime

from mstg.data import assign, digest, validate

from .geometry import check
from .inventory import groups
from .production import SOURCE, production, source_key
from .review import Review
from .risk import AUTO, EXCLUDED, HUMAN, POLICY, REVIEW, assess, calibration
from .work import fingerprint

# Reviewed run, tied to detector records, geometry, source hashes and decisions.
PILOT = "c92df4466e850ee8e4eeaa410ff881b6ca6efc1fa735b383b56e661ece44621a"
PILOT_LOG = "8fa2780a242dd0561df1b05491fba47b31fe073c1303061bcb4df76de8343d5a"
PLAN = "7181835162b023c4113facb68abae1547d726432971ea8687f9894303f244383"
IMPORT = "023e437a8f4bd4362fec4561995e2eaed74a794ed67adbbecf5787452b9bc297"

# Sheet and angle in the pinned pilot. These are optional owner-review previews only.
SUGGESTIONS = {
    (12, 45): [181, 111, 161],
    (12, 60): [249, 223, 166],
    (13, 75): [302, 144, 150],
    (14, 45): [133, 85, 218],
    (14, 60): [217, 224, 211],
    (14, 75): [210, 215, 210],
    (17, 75): [240, 208, 157],
}


def profile(rows):
    validate(rows)
    if source_key(rows) != SOURCE:
        raise ValueError("Wrong TFD source or split")
    fixed = assign(rows, [378, 47, 47], 42)
    if any(
        a["split"] != b["split"] or str(a["seed"]) != "42" for a, b in zip(rows, fixed, strict=True)
    ):
        raise ValueError("Split or seed changed")


def resolve(original, group, full, pilot, sheet, offsets, cfg):
    """Derive a new row without writing or changing either review."""
    r = deepcopy(full)
    qc = assess(group, original, offsets, cfg)
    r["qc"] = qc
    qc["sheet"] = sheet
    qc["policy"] = POLICY
    qc["observations"] += list(r.get("annotations", []))
    if pilot is not None:
        if (
            dict(
                pilot,
                approved=None,
                status="pending" if pilot["status"] == "approved" else pilot["status"],
            )
            != full
        ):
            raise ValueError("Pilot correction or decision mismatch")
        qc["origin"] = "pilot"
        if (
            pilot["status"] == "approved"
            and pilot["approved"] == pilot["crop"]
            and not pilot["unresolved"]
        ):
            r.update(status=HUMAN, approved=pilot["crop"].copy())
        elif pilot["status"] == "exclude":
            r["status"] = EXCLUDED
        else:
            r["status"] = REVIEW
        qc["suggested"] = SUGGESTIONS.get((sheet, r["angle"]), r["crop"])
    else:
        if full["status"] != "pending" or full["manual"] or full["crop"] != original["proposal"]:
            raise ValueError("Unexpected full review change")
        qc["origin"] = "policy"
        r["status"] = REVIEW if qc["reasons"] else AUTO
        if r["status"] == AUTO and qc["target"]:
            i, j = qc["target"]
            r.update(crop=qc["suggested"], selection=f"scrfd {i} + retina {j}")
    r["unresolved"] = r["status"] in (REVIEW, EXCLUDED)
    if not r["unresolved"] and "unresolved" in r["warnings"]:
        r["warnings"].remove("unresolved")
    r["padding"] = check(r["crop"], (r["width"], r["height"])) if r["crop"] else None
    return r


def apply_owner(row, decision):
    """One explicit inspection per row. Exclusion reversal is a separate choice."""
    if decision["before"] != fingerprint(row):
        raise ValueError("Stale decision")
    if decision["action"] == "exclude":
        if not decision["reason"].strip():
            raise ValueError("Supply an exclusion reason")
        row.update(status=EXCLUDED, reason=decision["reason"], approved=None, unresolved=True)
    elif decision["action"] == "confirm":
        crop = decision["crop"]
        if decision.get("inspected") is not True:
            raise ValueError("Confirm target and facial coverage")
        if row["status"] == EXCLUDED and decision.get("reverse_exclusion") is not True:
            raise ValueError("Explicit owner reversal required")
        if row["status"] == EXCLUDED and crop == row["crop"]:
            raise ValueError("Correct the excluded crop first")
        if (
            "no_detection" in row["flags"]
            and crop == row["proposal"]
            and decision.get("verified_fallback") is not True
        ):
            raise ValueError("Confirm the tentative square explicitly or enter manual coordinates")
        padding = check(crop, (row["width"], row["height"]))
        if max(padding) > 0.10 * crop[2] or crop[2] < 0.21 * min(row["width"], row["height"]):
            raise ValueError("Excessive padding or undersized square")
        row.update(
            crop=crop,
            approved=crop.copy(),
            manual=True,
            selection="owner",
            status=HUMAN,
            reason="",
            unresolved=False,
            padding=padding,
        )
        if "unresolved" in row["warnings"]:
            row["warnings"].remove("unresolved")
        row["qc"]["suggested"] = crop.copy()
    else:
        raise ValueError("Unknown owner action")
    row["qc"]["origin"] = "owner"


def accepted(r):
    if not r["crop"] or r.get("unresolved"):
        return False
    if r["status"] == AUTO:
        return (
            r["approved"] is None
            and not r["manual"]
            and not r["qc"]["reasons"]
            and r["qc"]["origin"] == "policy"
            and r["qc"]["suggested"] == r["crop"]
        )
    return (
        r["status"] == HUMAN
        and r["approved"] == r["crop"]
        and r["qc"]["origin"] in ("pilot", "owner")
    )


class RiskReview:
    """Original proposal and edit files stay immutable. Only owner events are appended."""

    def __init__(self, folder, *, released=False):
        base = Review(folder, released=released)
        pilot = Review((folder if released else folder.parent) / "pilot")
        self.folder, self.plan, self.key, self.cfg, self.log = (
            folder,
            base.plan,
            base.key,
            base.cfg,
            base.log,
        )
        self.pilot = pilot
        if (pilot.key, digest(pilot.log), self.key, digest(self.log)) != (
            PILOT,
            PILOT_LOG,
            PLAN,
            IMPORT,
        ):
            raise ValueError("Evidence changed. Reconcile the original reviews before proceeding")
        if (
            self.cfg != production()
            or pilot.cfg != self.cfg
            or self.plan["signature"]["approved_pilot"] != pilot.key
        ):
            raise ValueError("Pilot or Configuration C mismatch")
        profile(base.rows())
        self.offsets = calibration(pilot)
        self.groups = {}
        self.base = base
        sheets = {sid: i for i, sid in enumerate(pilot.groups, 1)}
        for sid, group in groups(self.plan["rows"]).items():
            self.groups[sid] = [
                resolve(
                    r,
                    group,
                    base.groups[sid][i],
                    pilot.groups[sid][i] if sid in sheets else None,
                    sheets.get(sid),
                    self.offsets,
                    self.cfg,
                )
                for i, r in enumerate(group)
            ]
        self.owner = folder / "owner.jsonl"
        self.data = self.owner.read_bytes() if self.owner.exists() else b""
        self.count = 0
        self.chain = fingerprint([POLICY, PLAN, IMPORT, PILOT_LOG])
        for line in self.data.splitlines():
            self._batch(json.loads(line))

    def rows(self):
        return [r for g in self.groups.values() for r in g]

    def _batch(self, event, save=False):
        if event["previous"] != self.chain or not event["decisions"]:
            raise ValueError("Broken owner decision chain")
        changes = {}
        for d in event["decisions"]:
            key = d["subject"], d["angle"]
            if key in changes or d["angle"] not in range(0, 76, 15):
                raise ValueError("Duplicate or invalid angle")
            row = deepcopy(self.groups[key[0]][key[1] // 15])
            apply_owner(row, d)
            changes[key] = row
        if save:
            payload = (json.dumps(event, sort_keys=True, allow_nan=False) + "\n").encode()
            lock = self.folder / "owner.lock"
            lock.touch(exist_ok=False)
            try:
                if (self.owner.read_bytes() if self.owner.exists() else b"") != self.data:
                    raise ValueError("Concurrent review. Reopen")
                with self.owner.open("ab") as stream:
                    stream.write(payload)
                self.data += payload
            finally:
                lock.unlink()
        for (sid, angle), row in changes.items():
            self.groups[sid][angle // 15] = row
        self.chain = fingerprint(event)
        self.count += len(changes)

    def record(self, decisions):
        self._batch(
            {"previous": self.chain, "utc": datetime.now(UTC).isoformat(), "decisions": decisions},
            True,
        )

    def proof(self):
        return {
            "policy": POLICY,
            "pilot_log": PILOT_LOG,
            "owner_chain": self.chain,
            "owner_log": digest(self.owner) if self.owner.exists() else None,
            "states": dict(Counter(r["status"] for r in self.rows())),
        }

    def require_ready(self):
        profile(self.rows())
        if not all(accepted(r) for r in self.rows()):
            raise ValueError("Outstanding manual reviews or exclusions")
        replay = RiskReview(self.folder)
        if replay.rows() != self.rows() or replay.proof() != self.proof():
            raise ValueError("Changed review evidence")

    def copy_evidence(self, folder):
        (folder / "pilot").mkdir()
        for file in ("review.jsonl", "plan.json"):
            shutil.copyfile(self.pilot.folder / file, folder / "pilot" / file)
        if self.owner.exists():
            shutil.copyfile(self.owner, folder / self.owner.name)
