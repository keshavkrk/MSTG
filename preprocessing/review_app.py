"""Local Tk review. No network listener or uploads."""

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from PIL import ImageOps, ImageTk

from .geometry import render
from .review import NOTES
from .sheets import marked, previous_image
from .work import source


class App:
    def __init__(self, window, root, review, previous):
        self.window, self.root, self.review, self.previous = window, root, review, previous
        window.title("TFD | Review all six angles • click a preview for full size")
        self.sid = next(iter(review.groups))
        self.index = 0
        self.filter = tk.StringVar(value="All")
        self.coords = [tk.StringVar() for _ in range(3)]
        self.info = tk.StringVar()
        self.side = min(
            256, (window.winfo_screenwidth() - 80) // 6, (window.winfo_screenheight() - 285) // 3
        )
        nav = ttk.Frame(window)
        nav.pack(fill="x")
        for label, step in [("Previous", -1), ("Next", 1)]:
            ttk.Button(nav, text=label, command=lambda k=step: self.go(k)).pack(side="left")
        for mode in ("All", "Unreviewed", "Flagged"):
            ttk.Radiobutton(
                nav, text=mode, value=mode, variable=self.filter, command=lambda: self.go(0)
            ).pack(side="left")
        ttk.Label(nav, textvariable=self.info).pack(side="left")
        self.table = ttk.Frame(window)
        self.table.pack()
        tools = ttk.Frame(window)
        tools.pack()
        for name, var in zip(("X", "Y", "Side"), self.coords):
            ttk.Label(tools, text=name).pack(side="left")
            field = ttk.Entry(tools, width=7, textvariable=var)
            field.pack(side="left")
            field.bind("<Return>", lambda e: self.edit())
            for delta in (-5, 5):
                ttk.Button(
                    tools,
                    text=f"{delta:+}",
                    width=3,
                    command=lambda v=var, d=delta: self.edit(v, d),
                ).pack(side="left")
        ttk.Button(tools, text="Apply coordinates", command=self.edit).pack(side="left")
        self.options = ttk.Combobox(tools, state="readonly", width=24)
        self.options.pack(side="left")
        self.options.bind(
            "<<ComboboxSelected>>",
            lambda e: self.act("candidate", self.choices[self.options.current()]),
        )
        actions = ttk.Frame(window)
        actions.pack()
        self.alternative = tk.StringVar(value="V5")
        if review.cfg.get("framing"):
            notes = ttk.Frame(window)
            notes.pack()
            self.tags = {}
            for tag in NOTES:
                self.tags[tag] = tk.BooleanVar()
                ttk.Checkbutton(
                    notes,
                    text=tag.replace("_", " "),
                    variable=self.tags[tag],
                    command=lambda t=tag: self.act("annotate", t),
                ).pack(side="left")
            if "alternatives" in review.rows()[0]:
                ttk.Label(actions, text="Bottom row").pack(side="left")
                for mode in ("V5", "B", "C"):
                    ttk.Radiobutton(
                        actions, text=mode, variable=self.alternative, value=mode, command=self.show
                    ).pack(side="left")
        for label, action in [
            ("Reset", "reset"),
            ("Flag", "flag"),
            ("Exclude", "exclude"),
            ("Approve this angle", "approve"),
            ("Approve all six", "all"),
        ]:
            ttk.Button(actions, text=label, command=lambda a=action: self.act(a)).pack(side="left")
        self.show()

    def go(self, step):
        ids = list(self.review.groups)
        for i in range(len(ids)):
            sid = ids[(ids.index(self.sid) + step + i * (-1 if step < 0 else 1)) % len(ids)]
            rows = self.review.groups[sid]
            mode = self.filter.get()
            if (
                mode == "All"
                or (mode == "Unreviewed" and any(r["status"] == "pending" for r in rows))
                or (
                    mode == "Flagged"
                    and any(
                        r["status"] == "flag" or (r["warnings"] and r["status"] == "pending")
                        for r in rows
                    )
                )
            ):
                self.sid = sid
                self.show()
                return
        messagebox.showinfo("Review", "No remaining matches")

    def edit(self, var=None, delta=0):
        try:
            crop = [int(v.get()) + (delta if v is var else 0) for v in self.coords]
            self.act("edit", crop)
        except ValueError:
            messagebox.showerror("Crop", "Enter three integer coordinates")

    def act(self, action, value=None):
        try:
            if action in ("approve", "all"):
                if action == "all" and any(
                    r["status"] in ("flag", "exclude") for r in self.review.groups[self.sid]
                ):
                    raise ValueError("Resolve flags or exclusions individually first")
                current = self.review.groups[self.sid][self.index]["crop"]
                if not current or list(map(int, [v.get() for v in self.coords])) != current:
                    raise ValueError("Apply coordinates before approval")
                if not messagebox.askyesno(
                    "Confirm review",
                    "Inspected the target, pose, borders, padding and framing for "
                    + ("all six images?" if action == "all" else "this angle?"),
                ):
                    return
            if action in ("exclude", "flag"):
                value = simpledialog.askstring(
                    "Review reason", "Reason (one exclusion removes the entire subject from export)"
                )
                if value is None:
                    return
            self.review.update(
                self.sid,
                None if action == "all" else self.index,
                "approve" if action == "all" else action,
                value,
            )
            self.show()
        except ValueError as e:
            messagebox.showerror("Cannot save", str(e))

    def zoom(self, im):
        win = tk.Toplevel(self.window)
        photo = ImageTk.PhotoImage(im)
        view = ttk.Label(win, image=photo)
        view.image = photo
        view.pack()

    def show(self, index=None):
        if index is not None:
            self.index = index
        for widget in self.table.winfo_children():
            widget.destroy()
        group = self.review.groups[self.sid]
        sheet = f"Sheet {group[0]['sheet']}   " if "sheet" in group[0] else ""
        self.info.set(
            f"{sheet}Subject {self.sid}   Editing {group[self.index]['angle']}°   "
            f"{self.review.count} saved actions"
        )
        for i, r in enumerate(group):
            im = source(self.root, r)
            text = f"{r['angle']}° {r['status']}"
            ttk.Button(
                self.table,
                text=("▶ " if i == self.index else "") + text,
                command=lambda n=i: self.show(n),
            ).grid(column=i, row=0, sticky="ew")
            preview = render(im, r["crop"], self.review.cfg) if r["crop"] else None
            if "alternatives" in r:
                coords = r["alternatives"][self.alternative.get()]
                previous = render(im, coords, self.review.cfg) if coords else None
            else:
                previous = previous_image(self.previous, r)
            for j, pic in enumerate([marked(im, r), preview, previous], 1):
                if pic is None:
                    ttk.Label(self.table, text="No crop").grid(column=i, row=j)
                    continue
                photo = ImageTk.PhotoImage(ImageOps.contain(pic, (self.side, self.side)))
                label = ttk.Label(self.table, image=photo)
                label.image = photo
                label.bind("<Button-1>", lambda e, p=pic: self.zoom(p))
                label.grid(column=i, row=j)
            ttk.Label(
                self.table,
                text=(r["selection"] or "Select target")
                + "\n"
                + ", ".join(r["warnings"] + r.get("info", []))
                + " "
                + r["reason"],
                wraplength=self.side,
            ).grid(column=i, row=4, sticky="n")
        r = group[self.index]
        for tag, var in getattr(self, "tags", {}).items():
            var.set(tag in r["annotations"])
        for var, num in zip(self.coords, r["crop"] or ["", "", ""]):
            var.set(num)
        self.choices = [(n, i) for n, d in r["detections"].items() for i in range(len(d["hits"]))]
        self.options["values"] = [
            f"{n} {i + 1}  {r['detections'][n]['hits'][i]['score']:.3f}" for n, i in self.choices
        ]
        self.options.set("Choose target box")


def run(root, review, previous):
    window = tk.Tk()
    App(window, root, review, previous)
    window.mainloop()
