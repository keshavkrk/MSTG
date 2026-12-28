"""Strict release gates. Only synthetic tests should export before owner approval."""

import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

from mstg.data import ANGLES, EXTENSIONS, digest, inside, save_csv, validate

from .certification import RiskReview, accepted
from .geometry import check, render
from .production import SOURCE, VERSION, action, evidence, source_key
from .work import fingerprint, inventory, source, write


def verify(root, out, review, final=False):
    rows = review.rows()
    validate(rows)
    audit = inventory(out)
    expected = {r["source_path"]: r for r in audit}
    actual = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    }
    if actual != set(expected):
        raise ValueError("Raw inventory changed")
    if review.plan["kind"] == "full" and len(rows) != len(expected):
        raise ValueError("Incomplete candidate set")
    if final and review.plan["kind"] != "full":
        raise ValueError("Pilot cannot be exported")
    risk = isinstance(review, RiskReview)
    if final and risk:
        review.require_ready()
    if (
        final
        and not risk
        and review.cfg.get("framing") == "adaptive"
        and source_key(rows) == SOURCE
    ):
        raise ValueError("Use preprocessing.certify for the frozen TFD review")
    excluded = set()
    validated_pixels = set()
    for r in rows:
        ref = expected.get(r["source_path"])
        if not ref or any(r.get(k) != v for k, v in ref.items()):
            raise ValueError("Changed source metadata or split")
        image = source(root, r)
        if image.size != (r["width"], r["height"]):
            raise ValueError("Changed image dimensions")
        if r["crop"]:
            preview = render(image, r["crop"], review.cfg)
            if preview.size != (256, 256) or preview.mode != "RGB":
                raise ValueError("Invalid processed image")
            if risk and final:
                key = hashlib.sha256(preview.tobytes()).digest()
                if key in validated_pixels:
                    raise ValueError("Duplicate decoded image")
                validated_pixels.add(key)
        if r["status"] in ("exclude", "excluded") and r["reason"].strip():
            excluded.add(r["subject_id"])
        elif final and risk:
            if not accepted(r):
                raise ValueError("Outstanding risk review")
        elif final and (r["status"] != "approved" or not r["crop"] or r["crop"] != r["approved"]):
            raise ValueError("Unapproved or unresolved crop")
    kept = [r for r in rows if r["subject_id"] not in excluded]
    if final:
        validate(kept)
        if {r["split"] for r in kept} != {"train", "val", "test"}:
            raise ValueError("An entire split would be missing")
    summary = {
        "records": len(rows),
        "states": Counter(r["status"] for r in rows),
        "warnings": {
            a: Counter(f for r in rows if r["angle"] == a for f in r["warnings"]) for a in ANGLES
        },
        "excluded_subjects": len(excluded),
        "lost_adjacent_pairs": 5 * len(excluded),
        "retained_subjects": Counter(r["split"] for r in kept if r["angle"] == 0),
        "adjacent_pairs": 5 * (len(kept) // 6),
        "recursive_targets": 15 * (len(kept) // 6),
    }
    return kept, summary


def export(root, out, review, destination, version, approval):
    if version != VERSION and not re.fullmatch(r"v[1-9][0-9]*", version):
        raise ValueError("Expected version such as v5")
    target = destination / ("TFD_processed_" + version)
    if target.exists() or target.resolve().is_relative_to(root.resolve()):
        raise ValueError("Unsafe or existing export directory")
    if not approval or approval != fingerprint(review.rows()):
        raise ValueError("Supply the current validated review digest")
    kept, summary = verify(root, out, review, True)
    if version == VERSION and summary["excluded_subjects"]:
        raise ValueError("Exclusions change the approved profile. Review the split before release")
    proof = evidence(review, kept, summary["excluded_subjects"]) if version == VERSION else None
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        folder = Path(temp) / target.name
        rows = []
        pixels = {}
        for r in kept:
            path = f"crops/{r['subject_id']}/{r['angle']}.png"
            file = inside(folder, path)
            file.parent.mkdir(parents=True, exist_ok=True)
            crop = r["crop"]
            im = render(source(root, r), crop, review.cfg)
            key = hashlib.sha256(im.tobytes()).digest()
            if key in pixels and isinstance(review, RiskReview):
                raise ValueError("Duplicate decoded image")
            if pixels.setdefault(key, r["subject_id"]) != r["subject_id"]:
                raise ValueError("Duplicate crop across subjects")
            im.save(file)
            with Image.open(file) as saved:
                if saved.format != "PNG" or saved.mode != "RGB" or saved.size != (256, 256):
                    raise ValueError("Invalid exported PNG")
                saved.load()
            row = {
                k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                for k, v in r.items()
            }
            row.update(
                image_path=path,
                crop_hash=digest(file),
                x=crop[0],
                y=crop[1],
                side=crop[2],
                padding=json.dumps(check(crop, (r["width"], r["height"]))),
                action=action(r),
                version=version,
                config_version=review.cfg["version"],
            )
            rows.append(row)
            if proof:
                row["release_key"] = fingerprint(proof)
        validate(rows)
        save_csv(folder / "manifest.csv", rows)
        save_csv(
            folder / "splits.csv",
            [
                {"subject_id": r["subject_id"], "split": r["split"], "seed": r["seed"]}
                for r in rows
                if r["angle"] == 0
            ],
        )
        save_csv(folder / "quality.csv", review.rows())
        write(folder / "summary.json", summary)
        write(folder / "config.json", review.cfg)
        shutil.copyfile(review.log, folder / "review.jsonl")
        shutil.copyfile(review.folder / "plan.json", folder / "plan.json")
        if isinstance(review, RiskReview):
            review.copy_evidence(folder)
            replay = RiskReview(folder, released=True)
            if replay.rows() != kept or evidence(replay, kept, 0) != proof:
                raise ValueError("Release evidence changed during export")
        sha = digest(folder / "manifest.csv")
        if proof:
            write(folder / "release.json", dict(proof, manifest=sha))
        (folder / "manifest.sha256").write_text(sha)
        write(
            folder / "approval.json",
            {
                "review": approval,
                "plan": review.key,
                "manifest": sha,
                "dataset_fingerprint": fingerprint([sha, review.cfg, version]),
                "log": digest(folder / "review.jsonl"),
                "scope": "retained six-view subjects",
            },
        )
        if target.exists():
            raise FileExistsError(target)
        folder.rename(target)
    return target
