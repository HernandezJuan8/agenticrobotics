"""
label_grounding.py - fill in "matches_camera" (y / n) for every turn.

Opens a window on the Pi desktop that shows each turn's camera snapshot next to
the question, the detector's scene line and the robot's reply. Judge the reply
against the PHOTO, not against the scene line:

    y   everything the reply says about what is in view is true in the photo
        (a reply that makes no visual claim counts as y)
    n   the reply says something about the view that the photo contradicts
        (wrong object, missed an obvious object, wrong count / position, ...)

Keys: y / n, s = skip, b = back, q = save and quit. Saves after every answer to
robot_logs/turns.csv and robot_logs/grounding_log.csv (backups made first).
Only turns with no label yet are shown.

Run:  ~/CS687/bin/python label_grounding.py
"""

import base64
import csv
import io
import os
import shutil
import tkinter as tk
from datetime import datetime
from pathlib import Path

from PIL import Image

os.environ.setdefault("DISPLAY", ":0")   # works from an SSH terminal too

LOG_DIR = Path(__file__).parent / "robot_logs"
FILES = [LOG_DIR / "turns.csv", LOG_DIR / "grounding_log.csv"]
MAX_W, MAX_H = 800, 500


def load():
    tables, items = {}, []
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    for path in FILES:
        if not path.exists():
            continue
        shutil.copy(path, path.with_name(f"{path.name}.bak-{stamp}"))
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            fields, rows = rd.fieldnames, list(rd)
        col = next(c for c in fields if c.startswith("matches_camera"))
        qcol = "heard" if "heard" in fields else "question"
        tables[path] = (fields, rows)
        for r in rows:
            if not (r.get(col) or "").strip():
                items.append((path, r, col, qcol))
    return tables, items


def save(tables, path):
    fields, rows = tables[path]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def photo_for(path):
    img = Image.open(path)
    img.thumbnail((MAX_W, MAX_H))
    buf = io.BytesIO()
    img.save(buf, "PNG")          # Tk reads PNG natively; no ImageTk needed
    return tk.PhotoImage(data=base64.b64encode(buf.getvalue()))


def main():
    tables, items = load()
    if not items:
        print("Every turn already has a matches_camera label.")
        return
    print(f"{len(items)} turns to label. Backups made next to the CSVs.")

    root = tk.Tk()
    root.title("Grounding labels")
    img_lbl = tk.Label(root)
    img_lbl.pack(padx=10, pady=10)
    text = tk.Label(root, justify="left", anchor="w", wraplength=MAX_W,
                    font=("DejaVu Sans", 13))
    text.pack(fill="x", padx=10)
    tk.Label(root, fg="gray30", font=("DejaVu Sans", 11), wraplength=MAX_W,
             text="Judge the reply against the PHOTO.  y = matches   n = doesn't   "
                  "s = skip   b = back   q = quit").pack(pady=4)
    bar = tk.Frame(root)
    bar.pack(pady=8)
    state = {"i": 0}

    def show():
        i = state["i"]
        if i >= len(items):
            root.destroy()
            return
        path, r, col, qcol = items[i]
        snap = LOG_DIR / r.get("snapshot", "")
        if snap.is_file():
            img_lbl.photo = photo_for(snap)
            img_lbl.config(image=img_lbl.photo, text="")
        else:
            img_lbl.config(image="", text=f"(no snapshot: {snap.name})")
        cur = r.get(col) or "-"
        text.config(text=f"[{i + 1}/{len(items)}]  {r['timestamp']}   current label: {cur}\n\n"
                         f"You:      {r[qcol]}\n"
                         f"Detector: {r['scene']}\n"
                         f"Robot:    {r['reply']}")

    def answer(val):
        path, r, col, _ = items[state["i"]]
        if val is not None:
            r[col] = val
            save(tables, path)
        state["i"] += 1
        show()

    def back():
        state["i"] = max(0, state["i"] - 1)
        show()

    for label, cmd in [("y  matches", lambda: answer("y")),
                       ("n  doesn't", lambda: answer("n")),
                       ("s  skip", lambda: answer(None)),
                       ("b  back", back),
                       ("q  quit", root.destroy)]:
        tk.Button(bar, text=label, width=11, command=cmd).pack(side="left", padx=4)
    root.bind("y", lambda e: answer("y"))
    root.bind("n", lambda e: answer("n"))
    root.bind("s", lambda e: answer(None))
    root.bind("b", lambda e: back())
    root.bind("q", lambda e: root.destroy())

    show()
    root.mainloop()
    print("Saved. Now run:  ~/CS687/bin/python evaluate.py")


if __name__ == "__main__":
    main()
