"""Deterministic V5.1 risk assessment. No identity matching or detector reruns."""

import math
from statistics import median

from .geometry import center, check, iou, placement

AUTO = "auto_validated"
HUMAN = "human_approved"
REVIEW = "manual_review_required"
EXCLUDED = "excluded"
POLICY = "v5.1-C-risk-2"


def paired(row):
    """Unique, corroborated observations, independent of the proposed crop."""
    a, b = (row["detections"][k]["hits"] for k in ("scrfd", "retina"))
    if (
        len(a) == len(b) == 1
        and iou(a[0]["box"], b[0]["box"]) >= 0.65
        and max(a[0]["score"], b[0]["score"]) >= 0.85
    ):
        return a[0]["box"]
    return None


def calibration(pilot):
    """Train-only median camera shifts relative to the 15 and 30 degree views."""
    offsets = {}
    for angle in range(0, 76, 15):
        for anchor in (15, 30):
            samples = []
            for group in pilot.groups.values():
                row, ref = group[angle // 15], group[anchor // 15]
                if row["split"] != "train" or ref["split"] != "train":
                    raise ValueError("Never calibrate on held-out subjects")
                if row["status"] != "approved" or ref["status"] != "approved":
                    continue
                a, b = paired(row), paired(ref)
                if a and b:
                    x, y, d = center(a)
                    u, v, s = center(b)
                    samples.append((x - u, y - v, d / s))
            if len(samples) < 8:
                raise ValueError("Insufficient pilot support")
            offsets[f"{angle}/{anchor}"] = [round(median(z), 5) for z in zip(*samples, strict=True)]
    return offsets


def consistency(box, group, angle, offsets):
    x, y, d = center(box)
    residuals = []
    for a in (15, 30):
        if a == angle:
            continue
        ref = paired(group[a // 15])
        if ref:
            u, v, s = center(ref)
            dx, dy, scale = offsets[f"{angle}/{a}"]
            residuals.append(
                [round(x - u - dx, 2), round(y - v - dy, 2), round(d / (s * scale), 4)]
            )
    return residuals


def plausible(residual, strict=False):
    x, y, ratio = residual
    if strict:
        return abs(x) <= 50 and abs(y) <= 78 and 0.75 <= ratio <= 1.35
    return abs(x) <= 85 and abs(y) <= 160 and 0.64 <= ratio <= 1.55


def frontal(group, offsets, cfg):
    """Require a unique two-detector match and two independent camera predictions."""
    r = group[0]
    a, b = (r["detections"][n]["hits"] for n in ("scrfd", "retina"))
    choices = []
    for i, h in enumerate(a):
        for j, k in enumerate(b):
            overlap = iou(h["box"], k["box"])
            residuals = consistency(h["box"], group, 0, offsets)
            if overlap < 0.60:
                continue
            # No fallback to first, largest or closest to image centre.
            if not residuals or not all(plausible(v) for v in residuals):
                continue
            crop = placement(h["box"], (r["width"], r["height"]), 0, cfg, r["reference"], k["box"])[
                "crop"
            ]
            strict = (
                len(residuals) == 2
                and all(plausible(v, True) for v in residuals)
                and overlap >= 0.75
                and min(h["score"], k["score"]) >= 0.60
                and max(h["score"], k["score"]) >= 0.90
            )
            others = [
                v for hits, index in ((a, i), (b, j)) for m, v in enumerate(hits) if m != index
            ]
            competitor = any(
                all(plausible(v) for v in consistency(o["box"], group, 0, offsets))
                or intersects(o["box"], crop)
                for o in others
            )
            choices.append((i, j, crop, strict and not competitor))
    return choices[0] if len(choices) == 1 else None


def intersects(box, crop):
    x, y, s = crop
    l, t, u, v = box
    return max(x, l) < min(x + s, u) and max(y, t) < min(y + s, v)


def assess(group, r, offsets, cfg):
    """Assess original proposals only. Return reasons, evidence and an optional target."""
    angle = r["angle"]
    a, b = (r["detections"][n]["hits"] for n in ("scrfd", "retina"))
    crop = r["proposal"]
    flags = set(r["flags"])
    notes = []
    reasons = []
    target = None
    if angle >= 60:
        notes.append("pitch_occlusion_possible")
    if "low_confidence" in flags:
        notes.append("low_confidence")
    if "source_edge" in flags:
        notes.append("source_edge")
    if "disagreement" in flags:
        notes.append("detector_disagreement")
    if "no_detection" in flags:
        notes.append("no_detection")
    if "multiple" in flags:
        notes.append("multiple")
    qc = {"observations": notes, "reasons": reasons, "target": None, "suggested": crop}
    if not a or not b:
        reasons.append("no_detection" if not a and not b else "single_detector")
        if max(len(a), len(b)) > 1:
            reasons.append("ambiguous_target")
        return qc
    i = j = 0
    if max(len(a), len(b)) > 1:
        target = frontal(group, offsets, cfg) if angle == 0 else None
        if not target:
            reasons.append("ambiguous_target")
            return qc
        i, j, crop, strong = target
        qc.update(target=[i + 1, j + 1], suggested=crop, corroborated=strong)
        if not strong:
            reasons.append("ambiguous_target")
    if not crop:
        reasons.append("missing_crop")
        return qc
    h, k = a[i], b[j]
    boxes = [h["box"], k["box"]]
    overlap = iou(*boxes)
    residuals = consistency(boxes[0], group, angle, offsets)
    qc.update(
        iou=round(overlap, 5), residuals=residuals, scores=[round(v["score"], 5) for v in (h, k)]
    )
    if overlap < 0.65:
        reasons.append("detector_disagreement")
    if max(h["score"], k["score"]) < 0.85:
        reasons.append("weak_pair")
    if not residuals or not all(plausible(v) for v in residuals):
        reasons.append("cross_angle_outlier")
    if not target and flags.intersection({"patch_risk", "position_or_scale", "tentative"}):
        reasons.append("unstable_target")
    if "blur" in flags:
        reasons.append("blur")
    w, height = r["width"], r["height"]
    x, y, s = crop
    if any(check(crop, (w, height))) or not 0.21 <= s / min(w, height) <= 0.95:
        reasons.append("size_or_padding")
    if abs((x + s / 2) / w - 0.5) > 0.27 or abs((y + s / 2) / height - 0.5) > 0.36:
        reasons.append("off_center")
    areas = []
    bottom = []
    # A shortened frontal rectangle against the bottom edge can mean that the
    # original camera lost the lower face. Moving the square cannot recover it.
    if angle == 0 and any(v >= height - 2 and (v - t) < 1.15 * (u - l) for l, t, u, v in boxes):
        reasons.append("source_truncation")
    for l, t, u, v in boxes:
        areas.append((u - l) * (v - t) / s**2)
        bottom.append((y + s - v) / s)
        for gap, edge in zip(
            (l - x, t - y, x + s - u, y + s - v), (x, y, w - x - s, height - y - s), strict=True
        ):
            if gap < 0:
                reasons.append("crop_cuts_box")
            elif gap < 0.025 * s and edge > 0:
                reasons.append("tight_margin")
            elif gap < 0.04 * s and edge == 0:
                notes.append("source_margin")
    qc.update(occupancy=[round(v, 4) for v in areas], lower_gap=[round(v, 4) for v in bottom])
    if min(areas) < 0.39 or max(bottom) > 0.095 or min(areas) < 0.78 * max(areas):
        reasons.append("background_or_extent")
    if angle >= 45 and abs(boxes[0][1] - boxes[1][1]) > 0.08 * s:
        reasons.append("extent_disagreement")
    if not all(math.isfinite(z) for z in (*areas, *bottom, overlap, h["score"], k["score"])):
        raise ValueError("Nonfinite evidence")
    qc.update(reasons=list(dict.fromkeys(reasons)), observations=list(dict.fromkeys(notes)))
    return qc
