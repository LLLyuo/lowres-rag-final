# -*- coding: utf-8 -*-
"""Automated real-Tk recording: drive the GUI through 4 demo states and grab frames."""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import tkinter as tk  # noqa: E402
from PIL import ImageGrab  # noqa: E402
from app import App  # noqa: E402

FRAMES = os.path.join(ROOT, "recording", "frames")
os.makedirs(FRAMES, exist_ok=True)


def main():
    for name in os.listdir(FRAMES):
        if name.startswith("cap_") and name.endswith(".png"):
            os.remove(os.path.join(FRAMES, name))
    root = tk.Tk()
    root.geometry("1260x800+70+40")
    app = App(root)
    root.update()
    root.geometry("1260x800+70+40")
    root.update()
    hwnd = root.winfo_id()
    print("window hwnd", hwnd, "size", root.winfo_width(), root.winfo_height())
    DURATION = 49.0
    FPS = 4.0
    events = [
        (0.3, lambda: app.run_index(0, "astar")),
        (0.5, lambda: app.out.yview_moveto(0.0)),
        (5.0, lambda: app.out.yview_moveto(0.55)),
        (8.5, lambda: app.out.yview_moveto(1.0)),
        (13.0, lambda: app.run_index(8, "astar")),
        (13.2, lambda: app.out.yview_moveto(0.0)),
        (17.0, lambda: app.out.yview_moveto(0.55)),
        (21.0, lambda: app.out.yview_moveto(1.0)),
        (25.0, lambda: app.run_index(8, "mcts")),
        (25.2, lambda: app.out.yview_moveto(0.25)),
        (30.0, lambda: app.out.yview_moveto(1.0)),
        (34.0, lambda: app.run_index(6, "astar")),
        (34.2, lambda: app.out.yview_moveto(0.0)),
        (38.0, lambda: app.out.yview_moveto(0.55)),
        (42.0, lambda: app.out.yview_moveto(1.0)),
    ]
    state = {"t0": time.time(), "nf": 0, "ei": 0, "done": False}

    def tick():
        if state["done"]:
            return
        now = time.time() - state["t0"]
        while state["ei"] < len(events) and now >= events[state["ei"]][0]:
            try:
                events[state["ei"]][1]()
            except Exception as exc:
                print("event error", exc)
            state["ei"] += 1
            root.update_idletasks()
        due = state["nf"] / FPS
        if now >= due:
            try:
                # Window-specific capture via PrintWindow: never grabs other desktop windows.
                img = ImageGrab.grab(window=hwnd)
                img.save(os.path.join(FRAMES, "cap_%04d.png" % state["nf"]))
            except Exception as exc:
                print("grab error", exc)
            state["nf"] += 1
        if now >= DURATION:
            state["done"] = True
            root.destroy()
            return
        root.after(40, tick)

    root.after(80, tick)
    root.mainloop()
    print("captured", state["nf"], "frames")


if __name__ == "__main__":
    main()
