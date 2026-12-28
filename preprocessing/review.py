"""Append-only review decisions. Replaying a correction revokes approval."""

import json
from copy import deepcopy
from datetime import UTC, datetime

from .geometry import TARGET_FLAGS, check, paired_box, placement, refresh
from .inventory import groups
from .work import fingerprint, read, write

NOTES = (
    "source_clipping",
    "natural_occlusion",
    "intentional_trim",
    "crop_loss",
    "excess_background",
    "wrong_target",
)


def change(row, action, cfg, value=None):
    size = row["width"], row["height"]
    if action in ("edit", "reset", "candidate"):
        if action == "edit":
            check(value, size)
            crop, selection = value, "manual"
        elif action == "candidate":
            name, index = value
            hit = dict(row["detections"][name]["hits"][index], name=name)
            crop = placement(
                hit["box"],
                size,
                row["angle"],
                cfg,
                row["reference"],
                paired_box(row["detections"], hit),
            )["crop"]
            selection = f"{name} {index + 1}"
        else:
            crop = row["proposal"]
            selection = (
                row["hit"]["name"] + " 1" if row["hit"] and "multiple" not in row["flags"] else ""
            )
        row.update(
            crop=crop,
            manual=action != "reset",
            selection=selection,
            status="pending",
            approved=None,
            reason="",
        )
        if "annotations" in row:
            row["annotations"] = [
                a for a in row["annotations"] if a in ("source_clipping", "natural_occlusion")
            ]
    elif action == "annotate":
        if "annotations" not in row or value not in NOTES:
            raise ValueError("Unknown observation")
        notes = set(row["annotations"])
        notes.symmetric_difference_update([value])
        row.update(annotations=sorted(notes), approved=None)
        if row["status"] == "approved":
            row["status"] = "pending"
    elif action == "approve":
        if set(row.get("annotations", [])) & {"crop_loss", "wrong_target"}:
            raise ValueError("Correct the target or crop before approval")
        if not row["manual"] and TARGET_FLAGS.intersection(row["flags"]):
            raise ValueError("Select the target explicitly or set a manual square first")
        check(row["crop"], size)
        row.update(status="approved", approved=row["crop"].copy(), reason="")
    elif action in ("flag", "exclude"):
        if action == "exclude" and not (value or "").strip():
            raise ValueError("Exclusion reason required")
        row.update(status=action, approved=None, reason=value or "")
    else:
        raise ValueError("Unknown review action")


class Review:
    def __init__(self, folder, *, released=False):
        self.folder = folder
        self.plan = read(folder / "plan.json")
        self.cfg = self.plan["config"]
        self.key = fingerprint(self.plan)
        if self.plan["kind"] != ("full" if released else folder.name) or any(
            r["status"] != "pending"
            or r["approved"] is not None
            or r["manual"]
            or r["crop"] != r["proposal"]
            for r in self.plan["rows"]
        ):
            raise ValueError("Expected original pending proposals")
        self.groups = groups(deepcopy(self.plan["rows"]))
        self.log = folder / "review.jsonl"
        self.count = 0
        self.length = self.log.stat().st_size if self.log.exists() else 0
        if self.log.exists():
            with self.log.open(encoding="utf8") as f:
                for line in f:
                    self.apply(json.loads(line), False)

    def apply(self, event, save):
        if event["plan"] != self.key or event["number"] != self.count:
            raise ValueError("Review log does not match plan or sequence")
        sid = event["subject"]
        group = deepcopy(self.groups[sid])
        for i in event["indices"]:
            change(group[i], event["action"], self.cfg, event["value"])
        refresh(group)
        if save:
            if (self.log.stat().st_size if self.log.exists() else 0) != self.length:
                raise ValueError("Review changed in another session. Reopen before editing")
            event["coordinates"] = [r["crop"] for r in group]
            with self.log.open("a", encoding="utf8") as f:
                f.write(json.dumps(event) + "\n")
            self.length = self.log.stat().st_size
        elif event["coordinates"] != [r["crop"] for r in group]:
            raise ValueError("Review replay changed coordinates")
        self.groups[sid] = group
        self.count += 1

    def update(self, sid, index, action, value=None):
        self.apply(
            {
                "subject": sid,
                "indices": [index] if index is not None else list(range(6)),
                "action": action,
                "value": value,
                "plan": self.key,
                "number": self.count,
                "utc": datetime.now(UTC).isoformat(),
            },
            True,
        )

    def rows(self):
        return [r for group in self.groups.values() for r in group]


def proposal_plan(out, kind, rows, cfg, signature, resume):
    folder = out / kind
    file = folder / "plan.json"
    if file.exists():
        if not resume or read(file)["signature"] != signature:
            raise ValueError("Existing plan. Verify arguments and --resume or use fresh output")
    else:
        write(file, {"kind": kind, "config": cfg, "rows": rows, "signature": signature})
    return Review(folder)
