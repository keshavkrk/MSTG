"""Local V5.1 Configuration C audit, pilot, review and release."""

import argparse
from pathlib import Path

import yaml

from .detection import Detectors
from .export import export, verify
from .geometry import propose
from .inventory import groups, panel, scan
from .production import CONFIG, VERSION, production
from .review import Review, proposal_plan
from .sheets import reports, sheets
from .work import detect_rows, fingerprint, inventory, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["inspect", "pilot", "prepare", "review", "validate", "export"]
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/preprocessing_production"))
    parser.add_argument("--split", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--cache-from", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--owner-approved-pilot")
    parser.add_argument("--approved-review")
    parser.add_argument("--destination", type=Path, default=Path("outputs"))
    parser.add_argument("--version", default=VERSION)
    args = parser.parse_args()
    root, out, cmd = args.root, args.out, args.command
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    current = cfg == production()
    if current != (args.version == VERSION):
        parser.error("Legacy configurations require explicit matching --config and --version")
    if out.resolve() in {
        Path("reports/preprocessing_v5").resolve(),
        Path("reports/preprocessing_v5_1").resolve(),
    }:
        parser.error("Historical pilot is read-only. Use a separate production directory")
    print(
        "V5.1 Configuration C" if current else "LEGACY",
        cfg["version"],
        cfg.get("framing", "v5"),
        fingerprint(cfg),
        out,
    )
    if not root.is_dir() or out.resolve().is_relative_to(root.resolve()):
        parser.error("Supply a raw directory and separate work directory")
    for path in (args.previous, args.split.parent if args.split else None):
        if path and (
            not path.is_dir()
            or out.resolve() == path.resolve()
            or (path == args.previous and out.resolve().is_relative_to(path.resolve()))
        ):
            parser.error("Check previous/split directory and separate output")
    if cmd == "inspect":
        if not args.split or (out / "audit.json").exists() or (out / "inventory.csv").exists():
            parser.error(
                "Use --split and fresh work directory. Resume from pilot after inspection."
            )
        scan(root, args.split, out)
        print(read(out / "audit.json"))
        return
    if (
        cfg["size"] != 256
        or set(cfg["models"]) != {"retina", "scrfd"}
        or not 1 <= cfg["factor"] <= 2
    ):
        parser.error("Invalid detector set, expansion or resolution")
    if cmd in ("pilot", "prepare"):
        kind = "pilot" if cmd == "pilot" else "full"
        rows = inventory(out)
        if kind == "pilot":
            rows = panel(rows, args.count)
        else:
            pilot = Review(out / "pilot")
            if (
                args.owner_approved_pilot != pilot.key
                or pilot.cfg != cfg
                or pilot.plan["signature"]["inventory"]
                != read(out / "audit.json")["inventory_hash"]
            ):
                parser.error("Require explicit owner approval of this pilot plan and config")
        detector = Detectors(cfg, args.device)
        if kind == "full" and pilot.plan["signature"]["provider"] != detector.identity:
            parser.error("Qualify this detector runtime on a new pilot first")
        signature = {
            "inventory": read(out / "audit.json")["inventory_hash"],
            "config": cfg,
            "provider": detector.identity,
            "inputs": fingerprint(rows),
        }
        if kind == "full":
            signature["approved_pilot"] = pilot.key
        if not (out / kind / "plan.json").exists():
            detect_rows(root, out, rows, detector, args.cache_from)
            for g in groups(rows).values():
                propose(g, cfg)
        review = proposal_plan(out, kind, rows, cfg, signature, args.resume)
        _, summary = verify(root, out, review)
        write(out / kind / "summary.json", summary)
        if kind == "pilot":
            # Preserve initial proposal sheets even after review edits.
            baseline = review.plan["rows"]
            reports(out, baseline)
            sheets(root, out, baseline, cfg, args.previous)
        print(kind, "plan", review.key, summary)
        return
    full = args.full or cmd == "export"
    review = Review(out / ("full" if full else "pilot"))
    if full and review.plan["signature"].get("approved_pilot") != Review(out / "pilot").key:
        parser.error("Pilot plan or approval mismatch")
    if review.cfg != cfg:
        parser.error("Config changed since proposals")
    if cmd == "review":
        from .certification import PILOT, PLAN

        if review.key in (PLAN, PILOT):
            parser.error("Frozen review. Use python -m preprocessing.certify review --root PATH")
        from .review_app import run

        run(root, review, args.previous)
    elif cmd == "validate":
        _, summary = verify(root, out, review, full)
        if full and current:
            if summary["excluded_subjects"]:
                parser.error(
                    "Exclusions change the fixed split. Stop for an owner profile decision"
                )
            summary["validated_review"] = fingerprint(review.rows())
        write(review.folder / "validation.json", summary)
        print(summary)
        print(
            "Approved review digest" if full else "Pilot plan",
            fingerprint(review.rows()) if full else review.key,
        )
    else:
        if current and (
            not args.approved_review
            or read(review.folder / "validation.json").get("validated_review")
            != args.approved_review
        ):
            parser.error("Validate the current full review and supply its authorized digest")
        print(export(root, out, review, args.destination, args.version, args.approved_review))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise SystemExit(f"Stopped: {exc}") from exc
