"""Pose-preserving squares in oriented source coordinates."""

import math
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageOps


def check(crop, size):
    if not crop or len(crop) != 3 or any(type(i) is not int for i in crop):
        raise ValueError("Enter integer x, y, side")
    x, y, s = crop
    w, h = size
    if not (8 <= s <= max(w, h) * 2 and 0 <= x + s / 2 < w and 0 <= y + s / 2 < h):
        raise ValueError("Invalid crop center or size")
    return [max(0, -x), max(0, -y), max(0, x + s - w), max(0, y + s - h)]


def render(image, crop, cfg):
    if image.mode != "RGB" or cfg["size"] != 256:
        raise ValueError("Expected RGB and output size 256")
    x, y, s = crop
    l, t, r, b = check(crop, image.size)
    tile = image.crop((x + l, y + t, x + s - r, y + s - b))
    tile = ImageOps.expand(tile, (l, t, r, b), fill=(cfg["padding"],) * 3)
    method = cv2.INTER_AREA if s >= 256 else cv2.INTER_CUBIC
    return Image.fromarray(cv2.resize(np.asarray(tile), (256, 256), interpolation=method))


def center(box):
    x, y, u, v = box
    return (x + u) / 2, (y + v) / 2, max(u - x, v - y)


def fit(cx, cy, side, size):
    s = max(8, round(side))

    def start(c, n):
        return min(max(0, n - s), max(min(0, n - s), round(c - s / 2)))

    return [start(cx, size[0]), start(cy, size[1]), s]


def placement(box, size, angle, cfg, reference=0, verifier=None):
    """Return the desired square, the constrained square and the adjustment history."""
    if type(angle) is not int or angle not in range(0, 76, 15):
        raise ValueError("Supply a known TFD angle")
    l, t, r, b = box
    if not (0 <= l < r <= size[0] and 0 <= t < b <= size[1]):
        raise ValueError("Invalid detector box")
    cx, cy, d = center(box)
    mode = cfg.get("framing", "v5")
    reasons = []
    if mode == "v5":
        if angle >= 60:
            scales = {
                "box": d,
                "width_floor": cfg["width_floor"] * (r - l),
                "reference_floor": reference * cfg["extreme_floor"],
            }
            reasons.append(max(scales, key=scales.get))
            d = max(scales.values())
        factor = cfg["factor"]
        upward = cfg["extreme_up"] if angle >= 60 else cfg["up"]
    elif mode in ("tight", "adaptive"):
        band = angle // 30
        factor, upward = cfg["expansion"][band], cfg["shift"][band]
    else:
        raise ValueError("Unknown framing convention")
    side = max(8, round(d * factor))
    cy -= min(d * upward, (d * factor - (b - t)) / 2)
    initial = [round(cx - side / 2), round(cy - side / 2), side]
    if mode == "adaptive":
        # Protect the visible rectangle. Extend to a corroborating second box only
        # when it agrees closely enough to be useful for the same subject.
        if verifier and iou(box, verifier) >= 0.60:
            x, y, u, v = verifier
            l, t, r, b = min(l, x), min(t, y), max(r, u), max(b, v)
            reasons.append("paired_extent")
        cx = (l + r) / 2
        margin = cfg["lower_margin"] * d
        guard = cfg["steep_guard"] if angle >= 60 else cfg["side_guard"]
        minimum = max(8, math.ceil(guard * (r - l)), math.ceil(b) - math.floor(t))
        if angle >= 60 and reference:
            deficit = max(0, cfg["reference_ratio"] * reference - d)
            if deficit:
                reasons.append("soft_reference")
                minimum = max(minimum, round(factor * (d + cfg["reference_blend"] * deficit)))
            if d < cfg["patch_ratio"] * reference:
                minimum = max(minimum, round(reference))
                reasons.append("patch_risk")
        if minimum > side:
            reasons.append("coverage_guard")
        side = max(side, minimum)
        # Remove surplus when fitting would push the lower edge into clothing.
        # At a clipped chin retain a small upper context, never demand lost pixels.
        bottom = min(size[1], math.ceil(b + margin))
        if bottom - side < 0 or b + margin >= size[1] or side > min(size):
            safe = max(minimum, bottom - max(0, math.floor(t - margin)))
            reduced = max(
                math.ceil(r) - math.floor(l),
                math.ceil(b) - math.floor(t),
                min(side, safe, min(size)),
            )
            if reduced < side:
                reasons.append("boundary_reduce")
                side = reduced
        # Keep the extra context above a foreshortened face, not below the chin.
        cy = max(math.ceil(b), min(math.ceil(b + margin), math.floor(t) + side)) - side / 2
        reasons.append("lower_edge")
    desired = [round(cx - side / 2), round(cy - side / 2), side]
    crop = fit(cx, cy, side, size)
    move = [crop[i] - desired[i] for i in (0, 1)]
    if any(move):
        reasons.append("reposition")
    if any(check(crop, size)):
        reasons.append("padding")
    return {
        "initial": initial,
        "desired": desired,
        "crop": crop,
        "displacement": move,
        "adjustments": reasons,
        "factor": factor,
    }


def square(box, size, angle, cfg, reference=0):
    return placement(box, size, angle, cfg, reference)["crop"]


def iou(a, b):
    x, y, u, v = a
    l, t, r, h = b
    area = max(0, min(u, r) - max(l, x)) * max(0, min(v, h) - max(y, t))
    return area / ((u - x) * (v - y) + (r - l) * (h - t) - area)


def choose(detections, cfg):
    """Keep distinct candidates for the reviewer. Haar is a comparison only."""
    a, b = (detections[n]["hits"] for n in ("scrfd", "retina"))
    flags = []
    if max(len(a), len(b)) > 1:
        flags += ["multiple", "background_risk"]
    if bool(a) != bool(b) or (a and b and iou(a[0]["box"], b[0]["box"]) < cfg["agreement"]):
        flags.append("disagreement")
    if not (a or b):
        return None, ["no_detection"]
    name = "scrfd" if a else "retina"
    hit = dict((a or b)[0], name=name)
    if hit["score"] < cfg["low"]:
        flags.append("low_confidence")
    return hit, flags


def paired_box(detections, hit):
    """A unique overlapping pair permits a preview. Ambiguity still blocks approval."""
    if hit["name"] != "scrfd" or len(detections["scrfd"]["hits"]) != 1:
        return None
    matches = [h["box"] for h in detections["retina"]["hits"] if iou(hit["box"], h["box"]) >= 0.60]
    return matches[0] if len(matches) == 1 else None


TARGET_FLAGS = {
    "multiple",
    "tentative",
    "no_detection",
    "disagreement",
    "position_or_scale",
    "low_confidence",
    "patch_risk",
}


def independent(detections, size, angle, cfg):
    """A preview and reasons to withhold automatic output, using one image only."""
    hit, flags = choose(detections, cfg)
    if not hit or "multiple" in flags:
        return None, flags
    box = hit["box"]
    crop = placement(box, size, angle, cfg, verifier=paired_box(detections, hit))["crop"]
    if min(box[0], box[1], size[0] - box[2], size[1] - box[3]) < 3:
        flags.append("source_edge")
    if any(check(crop, size)):
        flags.append("padding")
    if cfg.get("framing") and crop[2] < 0.21 * min(size):
        flags.append("patch_risk")
    return crop, flags


def propose(group, cfg):
    reliable = []
    for r in group:
        hit, flags = choose(r["detections"], cfg)
        r.update(hit=hit, flags=flags)
        if hit and not flags:
            x, y, d = center(hit["box"])
            reliable.append(
                (r["angle"], x / r["width"], y / r["height"], d / min(r["width"], r["height"]))
            )
    scales = [d for a, x, y, d in reliable if a <= 30]
    for r in group:
        a, w, h = r["angle"], r["width"], r["height"]
        size = w, h
        ref = median(scales) * min(size) if scales else 0
        anchors = sorted(
            (p for p in reliable if p[0] != a and p[0] > 0), key=lambda p: abs(p[0] - a)
        )
        r.update(
            reference=ref,
            single=None,
            proposal=None,
            status="pending",
            manual=False,
            reason="",
            selection="",
            approved=None,
        )
        flags = r["flags"]
        layout = None
        if r.get("blur", math.inf) < cfg["blur"]:
            flags.append("blur")
        if r["hit"]:
            box = r["hit"]["box"]
            x, y, d = center(box)
            if min(box[0], box[1], w - box[2], h - box[3]) < 3:
                flags.append("source_edge")
            if anchors and a:
                _, px, py, pd = anchors[0]
                if (
                    math.hypot(x - px * w, y - py * h) > pd * min(size)
                    or not 0.55 < d / (pd * min(size)) < 1.7
                ):
                    flags.append("position_or_scale")
            other = paired_box(r["detections"], r["hit"])
            if cfg.get("framing") and not other and "disagreement" not in flags:
                flags.append("extent_mismatch")
            if "multiple" not in flags or (cfg.get("framing") and other):
                layout = placement(box, size, a, cfg, ref, other)
                r["proposal"] = layout["crop"]
                if "multiple" in flags:
                    flags.append("tentative")
                else:
                    r["selection"] = r["hit"]["name"] + " 1"
                if (
                    "patch_risk" in layout["adjustments"]
                    or cfg.get("framing")
                    and r["proposal"][2] < 0.21 * min(size)
                ):
                    flags.append("patch_risk")
                candidate, issues = independent(r["detections"], size, a, cfg)
                if not issues:
                    r["single"] = candidate
        if r["proposal"] is None and anchors and a:
            _, px, py, pd = anchors[0]
            side = round(max(ref, pd * min(size)) * cfg["factor"])
            r["proposal"] = fit(px * w, py * h, side, size)
            initial = [round(px * w - side / 2), round(py * h - side / 2), side]
            layout = {
                "initial": initial,
                "desired": initial,
                "crop": r["proposal"],
                "displacement": [r["proposal"][j] - initial[j] for j in (0, 1)],
                "adjustments": ["nearby_preview"],
                "factor": cfg["factor"],
            }
            flags.append("tentative")
        if a >= 60:
            flags.append("extreme")
        r["crop"] = r["proposal"]
        if cfg.get("framing") or cfg.get("trace"):
            if layout:
                r["layout"] = layout
            else:
                r["layout"] = {
                    "initial": None,
                    "desired": None,
                    "crop": r["crop"],
                    "displacement": None,
                    "adjustments": ["manual_target"],
                    "factor": None,
                }
        if cfg.get("framing"):
            r.update(annotations=[], framing=cfg["framing"])
    refresh(group)


def refresh(group):
    samples = [r["crop"][2] / min(r["width"], r["height"]) for r in group if r["crop"]]
    for r in group:
        flags = r["flags"].copy()
        w, h = r["width"], r["height"]
        if r["crop"]:
            x, y, s = r["crop"]
            pad = check(r["crop"], (w, h))
            if any(pad):
                flags.append("padding")
                if max(pad) > s * 0.1:
                    flags.append("excess_padding")
            if not 0.21 <= s / min(w, h) <= 0.95:
                flags.append("size")
            if abs((x + s / 2) / w - 0.5) > 0.27 or abs((y + s / 2) / h - 0.5) > 0.36:
                flags.append("off_center")
            if not 0.77 <= (s / min(w, h)) / median(samples) <= 1.30:
                flags.append("scale_jump")
            target = active_hit(r)
            if target:
                l, t, u, v = target["box"]
                if min(l - x, t - y, x + s - u, y + s - v) < 0.04 * s:
                    flags.append("clipping_risk")
        else:
            flags.append("unresolved")
        r["warnings"] = flags
        if "framing" in r:
            classify(r)


def active_hit(r):
    if "framing" in r and r["manual"] and r["selection"] != "manual":
        name, index = r["selection"].split()
        return r["detections"][name]["hits"][int(index) - 1]
    return r["hit"]


def classify(r):
    """Keep source limitations, crop risks and human observations distinct."""
    flags = r["warnings"]
    notes = r["annotations"]
    info = [f for f in flags if f == "extreme"]
    info += [f for f in notes if f in {"source_clipping", "natural_occlusion", "intentional_trim"}]
    warnings = [f for f in flags if f != "extreme"]
    warnings += [f for f in notes if f not in info]
    r["padding"] = None
    if r["crop"]:
        x, y, s = r["crop"]
        w, h = r["width"], r["height"]
        r["padding"] = check(r["crop"], (w, h))
        target = active_hit(r)
        if target:
            l, t, u, b = target["box"]
            if (u - l) * (b - t) < 0.25 * s * s or y + s - b > 0.25 * s:
                warnings.append("background_risk")
            # A small margin at the actual source edge is not a crop cut.
            if "clipping_risk" in warnings and all(
                gap >= 0.04 * s or edge <= 0
                for gap, edge in zip(
                    (l - x, t - y, x + s - u, y + s - b), (x, y, w - x - s, h - y - s)
                )
            ):
                warnings.remove("clipping_risk")
                warnings.append("source_margin")
    unresolved = not r["crop"] or not r["manual"] and bool(TARGET_FLAGS.intersection(flags))
    unresolved |= bool(set(notes) & {"wrong_target", "crop_loss"}) or r["status"] == "flag"
    r.update(info=info, warnings=list(dict.fromkeys(warnings)), unresolved=unresolved)


def single_image(image, angle, cfg, detector=None, manual=None):
    if type(angle) is not int or angle not in range(0, 76, 15):
        raise ValueError("Expected a supported TFD angle")
    image = ImageOps.exif_transpose(image).convert("RGB")
    if manual is None:
        if detector is None:
            raise ValueError("Supply a detector or manual square")
        manual, flags = independent(detector(image), image.size, angle, cfg)
        if flags or not manual:
            raise ValueError("Manual square required: " + ", ".join(flags))
    return render(image, manual, cfg)
