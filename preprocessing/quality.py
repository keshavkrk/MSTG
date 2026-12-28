"""Private, reproducible risk report and contact sheets for owner review."""

import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

from mstg.data import digest, save_csv

from .certification import accepted
from .geometry import render
from .risk import AUTO, EXCLUDED, REVIEW
from .sheets import grid, marked
from .work import fingerprint, source, write


def primary(r):
    if r["status"] == EXCLUDED:
        return "owner_exclusion"
    if r["status"] == REVIEW and r["qc"]["sheet"]:
        return "pending_pilot_edit"
    if r["status"] == REVIEW:
        return r["qc"]["reasons"][0]
    return r["status"]


def queue(rv):
    order = {
        "owner_exclusion": 0,
        "pending_pilot_edit": 1,
        "no_detection": 3,
        "ambiguous_target": 4,
    }

    def rank(r):
        p = primary(r)
        return (2 if not r["proposal"] else order.get(p, 5), p, r["angle"], r["subject_id"])

    return sorted((r for r in rv.rows() if not accepted(r)), key=rank)


def sample(rows):
    """One deterministic example per observed angle, evidence and disposition stratum."""
    selected = {}
    for r in sorted(rows, key=lambda r: fingerprint([42, r["sha256"]])):
        q = r["qc"]
        source_type = (
            "+".join(n for n in ("scrfd", "retina") if r["detections"][n]["hits"]) or "neither"
        )
        labels = set(q["observations"] + q["reasons"]) or {"routine"}
        for label in sorted(labels):
            key = (r["angle"], r["status"], source_type, label)
            selected.setdefault(key, r)
    chosen = {r["sha256"] for r in selected.values()}
    return [r for r in rows if r["sha256"] in chosen]


def sheets(folder, tag, items, root, rv, indices, per_page=6):
    for start in range(0, len(items), per_page):
        cols = []
        for r in items[start : start + per_page]:
            im = source(root, r)
            q = r["qc"]
            suggested = q["suggested"] if not accepted(r) else r["crop"]

            def tile(box, image=im):
                return render(image, box, rv.cfg) if box else None

            title = f"G{indices[r['subject_id']]}  {r['angle']} deg"
            if tag == "pilot_exceptions":
                title = f"Sheet {q['sheet']}  {r['angle']} deg"
                col = [
                    (title, im),
                    ("Saved / " + r["status"], tile(r["crop"])),
                    ("Suggested / owner decides", tile(suggested)),
                ]
            elif tag.startswith("frontal"):
                view = rv.groups[r["subject_id"]][1]
                col = [
                    (title, marked(im, dict(r, crop=suggested))),
                    (r["status"], tile(suggested)),
                    (
                        "15 deg reference",
                        render(source(root, view), view["crop"], rv.cfg) if view["crop"] else None,
                    ),
                ]
            else:
                col = [
                    (title, marked(im, r, False)),
                    (r["status"], tile(r["crop"])),
                    (primary(r), tile(suggested) if r["crop"] != suggested else marked(im, r)),
                ]
            cols.append(col)
        grid(folder / f"{tag}_{start // per_page + 1:02}.png", cols, 256, 240, compression=2)


def audit(root, out, rv):
    """Re-hash every source, generate each available preview and verify its decoded pixels."""
    rows = rv.rows()
    indices = {sid: i for i, sid in enumerate(rv.groups, 1)}
    report_id = fingerprint([rv.proof(), rows])
    parent = out / "risk"
    parent.mkdir(exist_ok=True)
    target = parent / report_id[:16]
    if target.exists():
        raise ValueError("Existing immutable report " + str(target))
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        folder = Path(tmp)
        (folder / "previews").mkdir()
        (folder / "suggestions").mkdir()
        table = {}
        raw_seen = set()
        seen = set()
        states = Counter()
        for i, (r, base) in enumerate(zip(rows, rv.base.rows(), strict=True)):
            im = source(root, r)
            raw_seen.add(hashlib.sha256(im.tobytes()).digest())
            n = indices[r["subject_id"]]
            name = f"{n:03}_{r['angle']:02}"
            path = ""
            checksum = ""
            preview = r["crop"] or r["qc"]["suggested"]
            if preview:
                pic = render(im, preview, rv.cfg)
                path = f"previews/{name}.png" if r["crop"] else f"suggestions/{name}.png"
                pic.save(folder / path, compress_level=2)
                with Image.open(folder / path) as saved:
                    if (
                        saved.format != "PNG"
                        or saved.size != (256, 256)
                        or saved.mode != "RGB"
                        or saved.tobytes() != pic.tobytes()
                    ):
                        raise ValueError("Invalid candidate")
                    key = hashlib.sha256(saved.tobytes()).digest()
                    if key in seen:
                        raise ValueError("Duplicate candidate pixels")
                    seen.add(key)
                checksum = digest(folder / path)
            q = r["qc"]
            if base["unresolved"]:
                states[r["status"]] += 1
            table[r["sha256"]] = {
                "group": n,
                "angle": r["angle"],
                "sheet": q["sheet"],
                "split": r["split"],
                "status": r["status"],
                "primary": primary(r),
                "reasons": " ".join(q["reasons"]),
                "observations": " ".join(q["observations"]),
                "origin": q["origin"],
                "source_path": r["source_path"],
                "source_sha256": r["sha256"],
                "prior_warning": base["unresolved"],
                "previous_crop": base["crop"],
                "crop": r["crop"],
                "recommended": q["suggested"],
                "preview": path,
                "png_sha256": checksum,
                "scrfd_count": len(r["detections"]["scrfd"]["hits"]),
                "retina_count": len(r["detections"]["retina"]["hits"]),
                "evidence": json.dumps(q, sort_keys=True),
                "decision_reason": r["reason"],
            }
            if (i + 1) % 500 == 0:
                print("Verified previews", i + 1, flush=True)
        if len(raw_seen) != len(rows):
            raise ValueError("Duplicate originals")
        cases = queue(rv)
        qc_sample = sample(rows)
        front = [r for r in rows if not r["proposal"]]
        pilot = [r for r in rows if r["qc"]["sheet"]]
        exceptions = [r for r in pilot if not accepted(r)]

        def subset(name, items):
            if items:
                save_csv(folder / (name + ".csv"), [table[r["sha256"]] for r in items])

        subset("candidates", rows)
        subset("exceptions", cases)
        subset("pilot_comparison", pilot)
        subset("frontal", front)
        subset("sample", qc_sample)
        subset("original_warnings", [r for r in rows if table[r["sha256"]]["prior_warning"]])
        sheets(folder, "pilot_exceptions", exceptions, root, rv, indices, 7)
        sheets(folder, "frontal", front, root, rv, indices)
        sheets(
            folder, "frontal_review", [r for r in front if not accepted(r)], root, rv, indices, 10
        )
        sheets(folder, "sample", qc_sample, root, rv, indices)
        calibrated = Counter()
        for g in rv.pilot.groups.values():
            for old in g:
                r = rv.groups[old["subject_id"]][old["angle"] // 15]
                label = old["status"]
                if label == "approved":
                    label = "edited" if old["crop"] != old["proposal"] else "unchanged"
                calibrated[label + ("_flagged" if r["qc"]["reasons"] else "_would_pass")] += 1
        summary = {
            "status": "AUDIT ONLY",
            "evidence": rv.proof(),
            "snapshot": report_id,
            "data_sha256": digest(folder / "candidates.csv"),
            "review_key": fingerprint(rows),
            "sources": len(raw_seen),
            "png": len(seen),
            "unset": sum(not r["crop"] for r in rows),
            "preview_only": sum(not r["crop"] and bool(r["qc"]["suggested"]) for r in rows),
            "subjects": len(rv.groups),
            "splits": Counter(r["split"] for r in rows if r["angle"] == 0),
            "initial_warnings": states,
            "exceptions": len(cases),
            "primary": Counter(primary(r) for r in cases),
            "by_angle": {
                a: Counter(r["status"] for r in rows if r["angle"] == a) for a in range(0, 76, 15)
            },
            "sample": len(qc_sample),
            "camera_offsets": rv.offsets,
            "calibration": calibrated,
            "manual_matches": sum(
                a["manual"] and a["crop"] == b["crop"]
                for a, b in zip(rv.base.rows(), rows, strict=True)
            ),
            "frontals": Counter(r["status"] for r in front),
            "frontals_changed_rank": sum(
                r["qc"]["target"] is not None and r["qc"]["target"] != [1, 1] for r in front
            ),
            "exclusion_subjects": len({r["subject_id"] for r in rows if r["status"] == EXCLUDED}),
            "auto_low_score": sum(
                "low_confidence" in r["flags"] and r["status"] == AUTO for r in rows
            ),
            "auto_source_edge": sum(
                "source_edge" in r["flags"] and r["status"] == AUTO for r in rows
            ),
            "auto_extreme": sum(r["angle"] >= 60 and r["status"] == AUTO for r in rows),
        }
        write(folder / "summary.json", summary)
        if target.exists():
            raise FileExistsError(target)
        folder.rename(target)
    print(target, summary["evidence"]["states"], len(cases), "decisions")
    return target
