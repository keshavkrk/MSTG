"""Inventory paired folders without generating a new split."""

import hashlib
import json
import re
from collections import Counter, defaultdict

from PIL import Image, ImageOps

from mstg.data import ANGLES, EXTENSIONS, digest, inside, read_csv, save_csv, validate


def rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def groups(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["subject_id"]].append(row)
    return {k: sorted(v, key=lambda r: int(r["angle"])) for k, v in sorted(result.items())}


def scan(root, split, out):
    if not root.is_dir() or "noisepic" in [p.lower() for p in root.resolve().parts]:
        raise ValueError("Use the extracted paired subject directory")
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Output inside raw directory")
    old = read_csv(split)
    if not old or not {"subject_id", "split"} <= old[0].keys():
        raise ValueError("Need a subject split or V3 manifest CSV")
    indexed = "angle" in old[0]
    parts, previous = {}, {}
    for r in old:
        sid = r["subject_id"]
        if parts.setdefault(sid, r["split"]) != r["split"]:
            raise ValueError("Split leakage")
        key = (sid, int(r["angle"]) if indexed else None)
        if key in previous:
            raise ValueError("Duplicate split record")
        previous[key] = r
    rows, seen, errors = [], set(), []
    folders = {d.name for d in root.iterdir() if d.is_dir()}
    if folders != set(parts):
        errors.append("Subject membership differs from existing split")
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        rel = path.relative_to(root)
        inside(root, rel.as_posix())
        sid = rel.parts[0]
        match = re.fullmatch(r"(?:image)?(0|15|30|45|60|75)", path.stem, re.IGNORECASE)
        angle = int(match[1]) if match else -1
        if len(rel.parts) == 3 and rel.parts[1] in map(str, ANGLES):
            a = int(rel.parts[1])
            angle = a if angle in (-1, a) else -1
        elif len(rel.parts) != 2:
            angle = -1
        ref = previous.get((sid, angle if indexed else None))
        row = {
            "subject_id": sid,
            "angle": angle,
            "source_path": rel.as_posix(),
            "width": 0,
            "height": 0,
            "mode": "",
            "orientation": 1,
            "sha256": digest(path),
            "split": parts.get(sid, ""),
            "seed": (ref or {}).get("seed", ""),
            "old_reason": (ref or {}).get("reason", ""),
            "status": "ok",
        }
        try:
            with Image.open(path) as im:
                row.update(mode=im.mode, orientation=im.getexif().get(274, 1))
            image = rgb(path)
            row.update(width=image.width, height=image.height)
            pixels = (image.size, hashlib.sha256(image.tobytes()).digest())
            if pixels in seen:
                row["status"] = "duplicate RGB"
            seen.add(pixels)
        except (OSError, ValueError, SyntaxError):
            row["status"] = "corrupt"
        if (
            ref is None
            or angle not in ANGLES
            or any(k in ref and ref[k] != row[k] for k in ("source_path", "sha256"))
        ):
            row["status"] += " source/split mismatch"
        rows.append(row)
    by_id = groups(rows)
    for sid in folders:
        counts = Counter(r["angle"] for r in by_id.get(sid, []))
        for a in ANGLES:
            if counts[a] != 1:
                errors.append(f"{sid}/{a}: {'duplicate' if counts[a] else 'missing'}")
    if indexed and len(old) != len(rows):
        errors.append("Different manifest length")
    if not rows:
        raise ValueError("No supported images")
    rows = [r for group in by_id.values() for r in group]
    save_csv(out / "inventory.csv", rows)
    summary = {
        "subjects": len(by_id),
        "images": len(rows),
        "splits": Counter(parts.values()),
        "sizes": Counter(f"{r['width']}x{r['height']} {r['mode']}" for r in rows),
        "issues": errors,
        "status": Counter(r["status"] for r in rows),
        "split_hash": digest(split),
        "inventory_hash": digest(out / "inventory.csv"),
    }
    (out / "audit.json").write_text(json.dumps(summary, indent=2))
    if errors or set(summary["status"]) != {"ok"}:
        raise ValueError("Inventory errors. Inspect audit.json and inventory.csv")
    validate(rows)
    return rows


def panel(rows, count):
    """Rank within training only. Reserve the last sixth for easier controls."""
    train = [g for g in groups(rows).values() if g[0]["split"] == "train"]
    if not 1 <= count <= len(train):
        raise ValueError("Invalid pilot size for training split")

    def difficulty(group):
        return sum(
            (1 + r["angle"] / 30) * (r["old_reason"] != "detected")
            + 8 * r["old_reason"].startswith("multiple")
            for r in group
        )

    train.sort(key=difficulty, reverse=True)
    easy = count // 6
    return [r for g in train[: count - easy] + (train[-easy:] if easy else []) for r in g]
