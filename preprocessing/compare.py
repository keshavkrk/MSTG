"""Read-only replay of the 24-subject V5 control and two alternative geometries."""

import argparse
from collections import Counter
from copy import deepcopy
from math import hypot
from pathlib import Path
from shutil import copyfile
from statistics import mean, median, pstdev
from time import perf_counter

import yaml
from PIL import Image

from mstg.data import ANGLES, digest, read_csv, save_csv

from .detection import Detectors
from .export import verify
from .geometry import TARGET_FLAGS, check, independent, propose, render, single_image
from .inventory import groups, panel
from .review import Review, proposal_plan
from .sheets import comparison_sheets
from .work import detector_key, fingerprint, inventory, read, source, write


def controls(root, old, cfg):
    """Require a matching cache, source hashes, detector identity, panel and split."""
    plan = Review(old / "pilot")
    if plan.count:
        raise ValueError("V5 review has changed. Reconcile annotations before comparison")
    detector = Detectors(cfg)
    key = detector_key(detector)
    rows = panel(inventory(old), 24)
    sig = plan.plan["signature"]
    if (
        fingerprint(rows) != sig["inputs"]
        or detector.identity != sig["provider"]
        or sig["inventory"] != read(old / "audit.json")["inventory_hash"]
    ):
        raise ValueError("Different V5 panel, inventory or provider")
    verify(root, old, plan)
    cached = plan.plan["rows"]
    if len(cached) != 144:
        raise ValueError("Expected the original 144-view pilot")
    for r, prior in zip(rows, cached, strict=True):
        if prior["detector_key"] != key or r["split"] != "train" or r["sha256"] != prior["sha256"]:
            raise ValueError("Stale V5 detector cache or changed panel")
        hits = read(old / "cache" / key / (r["sha256"] + ".json"))
        hits["haar"]["hits"].sort(key=lambda h: (h["box"], h["score"]))
        if hits != prior["detections"]:
            raise ValueError("Cache differs from saved control")
        r.update(detections=hits, detector_key=key, blur=prior["blur"])
    for file in ("PILOT_MANIFEST.csv", "PILOT_QUALITY_REPORT.csv"):
        control = read_csv(old / file)
        if {(r["subject_id"], int(r["angle"]), r["crop"]) for r in control} != {
            (r["subject_id"], r["angle"], str(r["crop"])) for r in cached
        }:
            raise ValueError("Control report differs from plan")
    return plan, rows


def measure(r, group, cfg, im, tile):
    """Bounding-box proxies only. A multiple detection is never ground truth."""
    x, y, s = r["crop"]
    trace = r["layout"]
    l, t, u, b = r["hit"]["box"]

    def coverage(box):
        left, top, right, bottom = box
        area = max(0, min(right, x + s) - max(left, x)) * max(0, min(bottom, y + s) - max(top, y))
        return area / ((right - left) * (bottom - top))

    sides = [item["crop"][2] for item in group]
    verifier = r["detections"]["retina"]["hits"]
    initial = trace["initial"]
    shift = [x + s / 2 - initial[0] - initial[2] / 2, y + s / 2 - initial[1] - initial[2] / 2]
    unresolved = bool(TARGET_FLAGS.intersection(r["flags"]))
    metrics = {
        "initial": initial,
        "initial_side": initial[2],
        "desired": trace["desired"],
        "crop": r["crop"],
        "side": s,
        "adjustments": trace["adjustments"],
        "factor": trace["factor"],
        "boundary_xy": trace["displacement"],
        "boundary_px": hypot(*trace["displacement"]),
        "center_delta_xy": shift,
        "padding": check(r["crop"], im.size),
        "margins": [l - x, t - y, x + s - u, y + s - b],
        "resize_ratio": 256 / s,
        "box_coverage": coverage((l, t, u, b)),
        "box_area_ratio": (u - l) * (b - t) / s**2,
        "box_width_ratio": (u - l) / s,
        "relative_side": s / median(sides),
        "subject_cv": pstdev(sides) / mean(sides),
        "reference": r["reference"],
        "retina_coverage": coverage(verifier[0]["box"]) if len(verifier) == 1 else None,
        "target_required": unresolved,
        "warnings": [f for f in r["warnings"] if f != "extreme"],
        "selection": r["selection"],
        "status": r["status"],
    }
    preview, reasons = independent(r["detections"], im.size, r["angle"], cfg)
    if reasons:
        try:
            single_image(im, r["angle"], cfg, lambda _: r["detections"])
        except ValueError as exc:
            if not str(exc).startswith("Manual square required"):
                raise
        else:
            raise ValueError("Unexpected automatic output")
        pic = render(im, preview, cfg) if preview else None
    else:
        pic = single_image(im, r["angle"], cfg, lambda _: r["detections"])
    if r["single"] != (None if reasons else preview):
        raise ValueError("Independent preview classification mismatch")
    state = (
        "automatic"
        if not reasons
        else "ambiguous"
        if "multiple" in reasons
        else "no_detection"
        if not preview
        else "review"
    )
    single = {
        "state": state,
        "reasons": reasons,
        "independent": preview,
        "group": r["crop"],
        "side_delta": preview[2] - s if preview else None,
        "center_delta_px": hypot(
            preview[0] + preview[2] / 2 - x - s / 2, preview[1] + preview[2] / 2 - y - s / 2
        )
        if preview
        else None,
        "reference_effect": bool(preview and preview != r["crop"]),
        "pixel_equal": pic.tobytes() == tile.tobytes() if pic else None,
    }
    return metrics, single, pic


def summarize(records, singles):
    result = {}
    for tag in ("A", "B", "C"):
        items = [r for r in records if r["config"] == tag]
        alone = [r for r in singles if r["config"] == tag]
        result[tag] = {}
        for angle in (*ANGLES, "all"):
            part = [r for r in items if angle == "all" or r["angle"] == angle]
            single = [r for r in alone if angle == "all" or r["angle"] == angle]
            summary = {
                key: median(r[key] for r in part)
                for key in (
                    "side",
                    "box_area_ratio",
                    "box_width_ratio",
                    "resize_ratio",
                    "subject_cv",
                )
            }
            summary.update(
                n=len(part),
                min_coverage=min(r["box_coverage"] for r in part),
                boundary_count=sum(bool(r["boundary_px"]) for r in part),
                boundary_mean=mean(r["boundary_px"] for r in part),
                padded=sum(any(r["padding"]) for r in part),
                warnings=Counter(f for r in part for f in r["warnings"]),
                target_required=sum(r["target_required"] for r in part),
                independent=Counter(r["state"] for r in single),
                auto_equal=sum(r["pixel_equal"] for r in single if r["state"] == "automatic"),
                preview_differences=sum(r["reference_effect"] for r in single),
            )
            result[tag][angle] = summary
    return result


def run(root: Path, old: Path, out: Path, cfg: dict):
    start = perf_counter()
    if (
        out.resolve().is_relative_to(root.resolve())
        or out.resolve().is_relative_to(old.resolve())
        or out.exists()
        and any(p.suffix != ".md" or not p.is_file() for p in out.iterdir())
    ):
        raise ValueError("Supply a separate fresh report directory")
    if cfg["framing"] != "adaptive":
        raise ValueError("Expected V5.1 adaptive configuration")
    control, panel_rows = controls(root, old, cfg)
    out.mkdir(parents=True, exist_ok=True)
    for file in ("inventory.csv", "audit.json"):
        copyfile(old / file, out / file)
    configs = {"A": control.cfg, "B": dict(cfg, framing="tight"), "C": cfg}
    variants = {}
    times = {}
    for tag, settings in configs.items():
        rows = deepcopy(panel_rows)
        variants[tag] = groups(rows)
        tick = perf_counter()
        for group in variants[tag].values():
            propose(group, dict(settings, trace=True))
        times[tag] = {"geometry_s": perf_counter() - tick, "render_s": 0}
        if tag == "A" and any(
            any(a[k] != b[k] for k in ("crop", "selection", "warnings", "single"))
            for a, b in zip(rows, control.plan["rows"], strict=True)
        ):
            raise ValueError("V5 control replay differs")
        write(out / "configurations" / (tag + ".json"), settings)
    comparisons, singles, quality, chosen = [], [], [], []
    for n, (sid, group) in enumerate(variants["C"].items(), 1):
        columns = []
        for i, r in enumerate(group):
            im = source(root, r)
            base = {"sheet": f"{n:02}", "subject_id": sid, "angle": r["angle"]}
            pics = {}
            r["alternatives"] = {}
            for tag, settings in configs.items():
                sample = variants[tag][sid][i]
                tick = perf_counter()
                tile = render(im, sample["crop"], settings)
                times[tag]["render_s"] += perf_counter() - tick
                path = Path("candidates") / tag / f"{n:02}" / f"{r['angle']}.png"
                (out / path).parent.mkdir(parents=True, exist_ok=True)
                tile.save(out / path, compress_level=2)
                with Image.open(out / path) as saved:
                    if (
                        saved.format != "PNG"
                        or saved.mode != "RGB"
                        or saved.size != (256, 256)
                        or saved.tobytes() != tile.tobytes()
                    ):
                        raise ValueError("Candidate lossless round trip failed")
                pics[tag] = tile
                r["alternatives"]["V5" if tag == "A" else tag] = sample["crop"]
                metrics, single, pic = measure(sample, variants[tag][sid], settings, im, tile)
                item = dict(base, config=tag, image_path=path.as_posix(), sha256=digest(out / path))
                comparisons.append(dict(item, **metrics))
                singles.append(dict(base, config=tag, **single))
                if tag == "C":
                    r.update(
                        sheet=base["sheet"],
                        candidate=path.as_posix(),
                        candidate_hash=item["sha256"],
                    )
                    quality.append(
                        {
                            k: r[k]
                            for k in (
                                "sheet",
                                "subject_id",
                                "angle",
                                "status",
                                "crop",
                                "info",
                                "warnings",
                                "unresolved",
                                "annotations",
                                "blur",
                                "padding",
                                "layout",
                                "single",
                            )
                        }
                    )
                    columns.append((r, im, pics, pic, single["state"]))
            chosen.append(r)
        comparison_sheets(out, n, columns)
        print("Compared six views on sheet", n, flush=True)
    sig = dict(control.plan["signature"], config=cfg, control=control.key)
    review = proposal_plan(out, "pilot", chosen, cfg, sig, False)
    _, summary = verify(root, out, review)
    write(out / "pilot" / "summary.json", summary)
    for name, records in (
        ("PILOT_MANIFEST", chosen),
        ("PILOT_QUALITY_REPORT", quality),
        ("V5_VS_V5_1_COMPARISON", comparisons),
        ("SINGLE_IMAGE_COMPARISON", singles),
    ):
        save_csv(out / (name + ".csv"), records)
    stats = summarize(comparisons, singles)
    write(
        out / "comparison.json",
        {
            "results": stats,
            "timings": times,
            "elapsed_s": perf_counter() - start,
            "plan": review.key,
            "control": control.key,
        },
    )
    print("Pending V5.1 pilot", review.key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--control", type=Path, default=Path("reports/preprocessing_v5"))
    parser.add_argument("--out", type=Path, default=Path("reports/preprocessing_v5_1"))
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config_v5_1.yaml"))
    args = parser.parse_args()
    run(args.root, args.control, args.out, yaml.safe_load(args.config.read_text(encoding="utf8")))
