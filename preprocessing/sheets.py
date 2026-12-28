"""Private pilot sheets and aggregate detection coverage."""

from collections import Counter
from statistics import mean

from PIL import Image, ImageDraw, ImageOps

from mstg.data import ANGLES, save_csv

from .geometry import render, square
from .inventory import groups, rgb
from .work import source


def marked(image, r, boxes=True):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    if boxes:
        for name, color in (("haar", "yellow"), ("retina", "cyan"), ("scrfd", "magenta")):
            for j, hit in enumerate(r["detections"][name]["hits"]):
                draw.rectangle(hit["box"], outline=color, width=3)
                draw.text(
                    (5, 5 + 20 * ({"haar": 0, "retina": 1, "scrfd": 2}[name]) + 60 * j),
                    f"{name} {j + 1} {hit['score']:.2f}",
                    fill=color,
                    stroke_width=2,
                    stroke_fill="black",
                    font_size=18,
                )
    if r["crop"]:
        x, y, s = r["crop"]
        draw.rectangle((x, y, x + s - 1, y + s - 1), outline="lime", width=4)
    return image


def previous_image(previous, r):
    if previous:
        path = previous / "crops" / r["subject_id"] / (str(r["angle"]) + ".png")
        if path.is_file():
            return rgb(path)


def grid(path, columns, width=360, height=280, *, compression=6):
    result = Image.new("RGB", (width * len(columns), (height + 26) * len(columns[0])), "#171b23")
    draw = ImageDraw.Draw(result)
    for i, col in enumerate(columns):
        for j, (label, im) in enumerate(col):
            x, y = i * width, j * (height + 26)
            draw.text((x + 6, y + 3), label, fill="white", font_size=16)
            if im:
                pic = ImageOps.contain(im, (width - 2, height))
                result.paste(pic, (x + (width - pic.width) // 2, y + 25))
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path, compress_level=compression)


def comparison_sheets(out, n, columns):
    """Keep square thumbnails at native 256px and label tentative previews."""
    file = f"{n:02}.png"
    panels = {
        name: []
        for name in (
            "contact_sheets",
            "boundaries",
            "extreme_angle_examples",
            "single_image",
            "source_clipping_examples",
            "remaining_unresolved",
            "tighter_crop_risks",
            "wider_examples",
            "sheet16_comparison",
        )
    }
    for row, raw, pics, single, state in columns:
        a = row["angle"]
        label = f"{n:02} / {a} deg"

        def version(tag, title, row=row, pics=pics):
            s = row["alternatives"][tag][2]
            return (f"{title}   {s}px", pics["A" if tag == "V5" else tag])

        original = (label + "   Original", raw)
        outline = (label + "   C in green", marked(raw, row, False))
        selected = ("V5.1 = C   " + ("Check target" if row["unresolved"] else "Pending"), pics["C"])
        stack = [
            original,
            version("V5", "A   V5"),
            version("B", "B   Tight"),
            version("C", "C   Adaptive"),
            selected,
        ]
        panels["contact_sheets"].append(stack)
        panels["boundaries"].append([outline])
        panels["single_image"].append([original, selected, ("Independent   " + state, single)])
        detail = [outline, *stack[1:4]]
        if a >= 60:
            panels["extreme_angle_examples"].append(detail)
        if "source_edge" in row["warnings"]:
            panels["source_clipping_examples"].append([original, *detail])
        if row["unresolved"]:
            panels["remaining_unresolved"].append(
                [(label + "   Verify target", marked(raw, row)), *detail]
            )
        if row["crop"][2] > row["alternatives"]["B"][2]:
            panels["wider_examples"].append(detail)
        if (n, a) in {(19, 75), (17, 75), (7, 75), (15, 60)}:
            panels["tighter_crop_risks"].append([original, *detail])
        if n == 16 and a in (15, 30, 45, 75):
            old = marked(raw, dict(row, crop=row["alternatives"]["V5"]), False)
            panels["sheet16_comparison"].append(
                [original, (label + "   A in green", old), outline, *stack[1:4]]
            )
    for folder, items in panels.items():
        if items:
            wide = folder in {"sheet16_comparison", "boundaries"}
            grid(
                out / folder / file,
                items,
                width=642 if wide else 344,
                height=480 if wide else 256,
                compression=2,
            )


def sheets(root, out, rows, cfg, previous):
    extreme, issues = [], []
    for n, group in enumerate(groups(rows).values(), 1):
        columns, variants = [], []
        for r in group:
            im = source(root, r)
            label = f"{n:02} / {r['angle']} deg"
            crop = render(im, r["crop"], cfg) if r["crop"] else None
            col = [
                (label + " raw", im),
                ("V3", previous_image(previous, r)),
                ("Green proposal / detector boxes", marked(im, r)),
                (r["selection"] or "Manual target required", crop),
            ]
            columns.append(col)
            if r["angle"] >= 60:
                extreme.append([col[0], col[2], col[3]])
            reasons = set(r["warnings"]) - {"extreme"}
            if reasons:
                issues.append([(label + " " + ",".join(sorted(reasons))[:22], col[2][1]), col[3]])
            if cfg.get("framing"):
                independent = render(im, r["single"], cfg) if r["single"] else None
                variants.append([(label + " group", crop), ("Independent or manual", independent)])
                if previous is None:
                    col[1] = ("Independent or manual", independent)
                continue
            variants.append(
                [
                    (
                        label + f" x{f}",
                        render(
                            im,
                            square(
                                r["hit"]["box"],
                                im.size,
                                r["angle"],
                                dict(cfg, factor=f),
                                r["reference"],
                            ),
                            cfg,
                        )
                        if r["hit"] and "multiple" not in r["flags"]
                        else None,
                    )
                    for f in (1.25, 1.4, 1.55)
                ]
                + [
                    (
                        "Single image or manual required",
                        render(im, r["single"], cfg) if r["single"] else None,
                    )
                ]
            )
        grid(out / "contact_sheets" / f"{n:02}.png", columns)
        grid(out / "margins" / f"{n:02}.png", variants, 266, 256)
    for folder, items in (("extreme_angle_examples", extreme), ("unresolved_examples", issues)):
        (out / folder).mkdir(exist_ok=True)
        for i in range(0, len(items), 6):
            grid(out / folder / f"{i // 6 + 1:02}.png", items[i : i + 6])


def reports(out, rows):
    save_csv(out / "PILOT_MANIFEST.csv", rows)
    save_csv(
        out / "PILOT_QUALITY_REPORT.csv",
        [
            {
                k: r[k]
                for k in ("subject_id", "angle", "status", "warnings", "crop", "single", "blur")
            }
            for r in rows
        ],
    )
    summary, benchmark = {}, []
    for a in ANGLES:
        subset = [r for r in rows if r["angle"] == a]
        summary[a] = Counter(f for r in subset for f in r["warnings"])
        for name in ("scrfd", "retina", "haar"):
            runs = [r["detections"][name] for r in subset]
            counts = [len(d["hits"]) for d in runs]
            benchmark.append(
                {
                    "angle": a,
                    "detector": name,
                    "total": len(subset),
                    "miss": counts.count(0),
                    "unique": counts.count(1),
                    "multiple": sum(c > 1 for c in counts),
                    "retry_recovered": sum(not d["initial"] and bool(d["hits"]) for d in runs),
                    "mean_ms": round(mean(d["ms"] for d in runs), 2),
                    "correctness": "unverified",
                }
            )
    save_csv(out / "DETECTOR_BENCHMARK.csv", benchmark)
    return summary
