"""Build a new private experimental archive from pinned reviews and owner records."""

import argparse
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from mstg.config import load
from mstg.data import digest, save_csv
from mstg.experimental import NAME, derive, record, splits
from mstg.production import preflight
from preprocessing.certification import RiskReview
from preprocessing.export import verify
from preprocessing.geometry import render
from preprocessing.work import source, write


def build(root, work, output):
    review = RiskReview(work / "full")
    owner = work / "experimental"
    rows, proof = derive(review, owner)
    verify(root, work, review)
    output.mkdir(exist_ok=True, parents=True)
    target = output / (NAME + ".zip")
    if (
        target.exists()
        or (output / NAME).exists()
        or output.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Use fresh paths outside raw data")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp) / NAME
        folder.mkdir()
        for key in ("plan.json", "review.jsonl"):
            shutil.copyfile(review.folder / key, folder / key)
        review.copy_evidence(folder)
        for key in ("authorization.json", "confirmation.json"):
            shutil.copyfile(owner / key, folder / key)
        write(folder / "config.json", review.cfg)
        save_csv(folder / "splits.csv", splits(rows))
        records = []
        for i, r in enumerate(rows, 1):
            path = folder / record(r, proof, "")["image_path"]
            path.parent.mkdir(exist_ok=True, parents=True)
            render(source(root, r), r["crop"], review.cfg).save(path, compress_level=2)
            records.append(record(r, proof, digest(path)))
            if i % 500 == 0:
                print("Rendered", i, flush=True)
        manifest = folder / "manifest.csv"
        save_csv(manifest, records)
        sha = digest(manifest)
        (folder / "manifest.sha256").write_text(sha)
        write(folder / "release.json", dict(proof, manifest=sha))
        cfg = load(Path("configs/experimental472.yaml"))
        cfg["approved_manifest"] = sha
        preflight(cfg, manifest, "single", "fresh")
        sums = {
            p.relative_to(folder).as_posix(): digest(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }
        (folder / "SHA256SUMS").write_bytes(
            "".join(f"{v}  {k}\n" for k, v in sums.items()).encode()
        )
        archive = Path(tmp) / target.name
        with ZipFile(archive, "x") as z:
            for key in [*sums, "SHA256SUMS"]:
                z.write(
                    folder / key,
                    f"{NAME}/{key}",
                    compress_type=ZIP_STORED if key.endswith(".png") else ZIP_DEFLATED,
                )
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP integrity failure")
        if target.exists() or (output / NAME).exists():
            raise FileExistsError(target)
        folder.rename(output / NAME)
        archive.rename(target)
    print(target.resolve(), target.stat().st_size, digest(target), sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", type=Path, default=Path("reports/preprocessing_production"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    build(args.root, args.work, args.output)
