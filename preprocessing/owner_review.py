"""Offline exception review. Saving a page never approves unticked views."""

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from PIL import ImageOps, ImageTk

from .geometry import placement, render
from .quality import primary, queue
from .risk import EXCLUDED
from .sheets import marked
from .work import fingerprint, source


def display(widget, im, size):
    photo = ImageTk.PhotoImage(ImageOps.contain(im, size))
    widget.configure(image=photo)
    widget.image = photo

    def zoom(_):
        win = tk.Toplevel(widget)
        img = ImageTk.PhotoImage(im)
        label = ttk.Label(win, image=img)
        label.image = img
        label.pack()

    widget.bind("<Button-1>", zoom)


class Card:
    def __init__(self, parent, root, rv, row, index, width, height):
        self.row = row
        self.cfg = rv.cfg
        self.image = source(root, row)
        self.size = width, height
        self.choice = tk.BooleanVar()
        self.reverse = tk.BooleanVar()
        self.fallback = tk.BooleanVar()
        self.exclude = tk.BooleanVar()
        self.shown = None
        self.frame = ttk.Frame(parent, padding=3, relief="groove")
        self.frame.pack(side="left", anchor="n")
        box = self.frame
        self.title = f"Group {index}   {row['angle']}°"
        ttk.Label(box, text=self.title + "   " + primary(row), wraplength=width).pack()
        ttk.Label(
            box, text="  ".join(row["qc"]["reasons"]) or row["reason"], wraplength=width
        ).pack()
        self.original = ttk.Label(box)
        self.original.pack()
        other = rv.groups[row["subject_id"]][1 if row["angle"] != 15 else 2]
        context = ttk.Label(box)
        context.pack()
        display(context, marked(source(root, other), other, False), (width, max(64, height // 2)))
        ttk.Label(box, text=f"Reference {other['angle']}°  /  proposed square below").pack()
        self.preview = ttk.Label(box)
        self.preview.pack()
        choices = {"Saved": row["crop"], "Suggested": row["qc"]["suggested"]}
        for name in ("scrfd", "retina"):
            for i, hit in enumerate(row["detections"][name]["hits"]):
                choices[f"{name} {i + 1}"] = placement(
                    hit["box"], self.image.size, row["angle"], rv.cfg, row["reference"]
                )["crop"]
        choices = {k: v for k, v in choices.items() if v}
        pick = ttk.Combobox(box, values=list(choices), state="readonly", width=20)
        pick.pack()
        pick.bind("<<ComboboxSelected>>", lambda _: self.set_crop(choices[pick.get()]))
        values = ttk.Frame(box)
        values.pack()
        self.coords = []
        for field in ("X", "Y", "Side"):
            ttk.Label(values, text=field).pack(side="left")
            var = tk.StringVar()
            self.coords.append(var)
            entry = ttk.Entry(values, textvariable=var, width=5)
            entry.pack(side="left")
            entry.bind("<Return>", lambda _: self.update())
            var.trace_add("write", self.invalidate)
        ttk.Button(box, text="Preview coordinates", command=self.update).pack()
        ttk.Checkbutton(box, text="Target and crop verified", variable=self.choice).pack()
        if "no_detection" in row["flags"]:
            ttk.Checkbutton(box, text="I verified this fallback", variable=self.fallback).pack()
        if row["status"] == EXCLUDED:
            ttk.Checkbutton(box, text="Reverse my exclusion", variable=self.reverse).pack()
        else:
            ttk.Checkbutton(box, text="Exclude with reason", variable=self.exclude).pack()
        initial = "Suggested" if "Suggested" in choices and row["unresolved"] else "Saved"
        if initial in choices:
            pick.set(initial)
            self.set_crop(choices[initial])
        else:
            display(self.original, marked(self.image, row), self.size)

    def invalidate(self, *_):
        self.shown = None
        self.choice.set(False)
        self.reverse.set(False)
        self.fallback.set(False)

    def set_crop(self, crop):
        for var, value in zip(self.coords, crop, strict=True):
            var.set(str(value))
        self.update()

    def update(self):
        self.invalidate()
        try:
            crop = [int(var.get()) for var in self.coords]
            pic = render(self.image, crop, self.cfg)
            display(self.preview, pic, self.size)
            display(self.original, marked(self.image, dict(self.row, crop=crop)), self.size)
            self.shown = crop
        except ValueError as exc:
            messagebox.showerror("Check coordinates", str(exc))

    def decision(self):
        row = self.row
        ident = {"before": fingerprint(row), "subject": row["subject_id"], "angle": row["angle"]}
        if self.exclude.get():
            if self.choice.get():
                raise ValueError("Choose only one action")
            reason = simpledialog.askstring(
                self.title, "Exclusion reason. An exclusion blocks this profile."
            )
            if not reason:
                raise ValueError("No exclusion reason. Page unchanged")
            return dict(ident, action="exclude", reason=reason)
        if not self.choice.get():
            return None
        if not self.shown:
            raise ValueError("Preview the new square first")
        return dict(
            ident,
            action="confirm",
            crop=self.shown,
            inspected=True,
            verified_fallback=self.fallback.get(),
            reverse_exclusion=self.reverse.get(),
        )


def run(root, rv, group=None):
    indices = {sid: i for i, sid in enumerate(rv.groups, 1)}
    if group is not None and group not in indices.values():
        raise ValueError("Invalid group")
    window = tk.Tk()
    window.title("V5.1 C  |  Owner inspection  |  Click any picture to enlarge")
    width = window.winfo_screenwidth()
    height = window.winfo_screenheight()
    count = max(1, min(6, (width - 80) // 265))
    side = min(256, (width - 80) // count - 12, max(115, (height - 360) // 3))
    toolbar = ttk.Frame(window)
    toolbar.pack()
    info = tk.StringVar()
    items = []
    page = 0
    cards = []
    canvas = tk.Canvas(
        window, width=min(width - 80, count * 280), height=min(height - 165, 3 * side + 295)
    )
    scroll = ttk.Scrollbar(window, orient="vertical", command=canvas.yview)
    across = ttk.Scrollbar(window, orient="horizontal", command=canvas.xview)
    canvas.configure(yscrollcommand=scroll.set, xscrollcommand=across.set)
    across.pack(side="bottom", fill="x")
    scroll.pack(side="right", fill="y")
    canvas.pack(expand=True, fill="both")
    body = ttk.Frame(canvas)
    canvas.create_window(0, 0, window=body, anchor="nw")
    body.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))

    def show(step=0):
        nonlocal page
        if (
            step
            and any(c.choice.get() or c.exclude.get() for c in cards)
            and not messagebox.askyesno("Unsaved choices", "Discard unsaved choices on this page?")
        ):
            return
        cards.clear()
        for widget in body.winfo_children():
            widget.destroy()
        items[:] = queue(rv) if group is None else list(rv.groups.values())[group - 1]
        pages = max(1, (len(items) + count - 1) // count)
        page = (page + step) % pages
        info.set(
            f"Page {page + 1}/{pages}   •   {len(queue(rv))} outstanding   •   {rv.count} owner actions"
        )
        for row in items[page * count : (page + 1) * count]:
            cards.append(Card(body, root, rv, row, indices[row["subject_id"]], 260, side))
        canvas.yview_moveto(0)
        if not items:
            messagebox.showinfo("Review complete", "Run validation before export")

    def save():
        try:
            selected = [d for card in cards if (d := card.decision())]
            if not selected:
                raise ValueError("Tick the inspected views first")
            reversals = sum(d.get("reverse_exclusion", False) for d in selected)
            if messagebox.askyesno(
                "Save owner decisions",
                f"Save {len(selected)} individually selected decisions including {reversals} exclusion reversals? Confirm you inspected each target, face coverage and borders.",
            ):
                rv.record(selected)
                show()
        except (OSError, ValueError) as exc:
            messagebox.showerror("Review stopped", str(exc))

    ttk.Button(toolbar, text="Previous", command=lambda: show(-1)).pack(side="left")
    ttk.Button(toolbar, text="Next", command=lambda: show(1)).pack(side="left")
    ttk.Button(toolbar, text="Save ticked views", command=save).pack(side="left")
    ttk.Label(toolbar, textvariable=info).pack(side="left")
    show()
    window.mainloop()
