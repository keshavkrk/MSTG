"""Private V5.1 C risk-based audit, review, validation and gated release."""

import argparse
from pathlib import Path

from .certification import RiskReview
from .export import export, verify
from .production import CONFIG, VERSION, revision
from .quality import audit, queue
from .work import fingerprint, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "review", "validate", "export"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports/preprocessing_production"))
    parser.add_argument("--destination", type=Path, default=Path("outputs"))
    parser.add_argument("--group", type=int)
    parser.add_argument("--approved-review")
    args = parser.parse_args()
    root, out = args.root, args.out
    if not root.is_dir() or out.resolve().is_relative_to(root.resolve()):
        parser.error("Use a separate work directory")
    rv = RiskReview(out / "full")
    todo = queue(rv)
    print(rv.proof()["states"], len(todo), "outstanding", flush=True)
    if args.command == "review":
        from .owner_review import run

        return run(root, rv, args.group)
    if args.command == "audit":
        verify(root, out, rv)
        return audit(root, out, rv)
    if todo:
        raise ValueError("Outstanding owner decisions or exclusions. Release blocked")
    key = fingerprint(rv.rows())
    report = out / "risk" / f"validated_{key}.json"
    proof = {
        "validated_review": key,
        "quality_control": rv.proof(),
        "code": revision(CONFIG.parent),
    }
    if args.command == "validate":
        verify(root, out, rv, True)
        if report.exists() and read(report) != proof:
            raise ValueError("Prior validation differs")
        if not report.exists():
            write(report, proof)
        print("Owner review digest", key)
        return
    if args.approved_review != key or not report.exists() or read(report) != proof:
        raise ValueError("Validate first and supply the exact separately authorized review digest")
    print(export(root, out, rv, args.destination, VERSION, args.approved_review))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Stopped: {exc}") from exc
