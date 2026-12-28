"""Immutable input checks and resumable private detector cache."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from mstg.data import digest, inside, read_csv, validate

from .inventory import rgb


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def inventory(out):
    path = out / "inventory.csv"
    if digest(path) != read(out / "audit.json")["inventory_hash"]:
        raise ValueError("Inventory changed")
    rows = read_csv(path)
    for r in rows:
        for key in ("angle", "width", "height", "orientation"):
            r[key] = int(r[key])
        r["integrity"] = r.pop("status")
        if r["integrity"] != "ok":
            raise ValueError("Invalid source")
    validate(rows)
    return rows


def source(root, row):
    path = inside(root, row["source_path"])
    if digest(path) != row["sha256"]:
        raise ValueError("Changed source")
    return rgb(path)


def detector_key(detector):
    return fingerprint(
        [
            detector.identity,
            digest(Path(__file__).with_name("detection.py")),
            {k: detector.cfg[k] for k in ("input", "retry", "threshold", "nms", "models")},
        ]
    )


def detect_rows(root, out, rows, detector, reuse=None):
    key = detector_key(detector)
    for i, r in enumerate(rows):
        cache = out / "cache" / key / (r["sha256"] + ".json")
        image = source(root, r)
        if reuse and not cache.exists():
            previous = reuse / "cache" / key / cache.name
            if previous.is_file():
                write(cache, read(previous))
        if not cache.exists():
            write(cache, detector(image))
        r["detections"] = read(cache)
        # Parallel Haar scans can enumerate the same faces in different orders.
        # Keep reviewer-facing candidate numbers stable across fresh runs.
        r["detections"]["haar"]["hits"].sort(key=lambda hit: (hit["box"], hit["score"]))
        r["detector_key"] = key
        gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        r["blur"] = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
        if (i + 1) % 24 == 0:
            print("Detector records", i + 1, flush=True)
