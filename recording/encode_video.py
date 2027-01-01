# -*- coding: utf-8 -*-
"""Encode title cards + captured GUI frames into a <=1-minute MP4 (run with OpenCV Python)."""
import glob
import os

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "final_lowres_rag", "recording")
FRAMES = os.path.join(OUT, "frames")
VIDEO = os.path.join(OUT, "低资源RAG推理系统_1分钟DEMO.mp4")
FPS = 4.0
INTRO_SEC = 4.0
OUTRO_SEC = 4.0
W, H = 1260, 701

writer = cv2.VideoWriter(VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
if not writer.isOpened():
    raise SystemExit("VideoWriter failed")
intro = cv2.resize(cv2.imread(os.path.join(FRAMES, "_intro.png")), (W, H))
outro = cv2.resize(cv2.imread(os.path.join(FRAMES, "_outro.png")), (W, H))
for _ in range(int(INTRO_SEC * FPS)):
    writer.write(intro)
caps = sorted(glob.glob(os.path.join(FRAMES, "cap_*.png")))
for p in caps:
    img = cv2.imread(p)
    if img is None:
        continue
    if img.shape[1] != W or img.shape[0] != H:
        img = cv2.resize(img, (W, H))
    writer.write(img)
for _ in range(int(OUTRO_SEC * FPS)):
    writer.write(outro)
writer.release()
cap = cv2.VideoCapture(VIDEO)
print("saved", VIDEO, "frames", len(caps), "fps", cap.get(cv2.CAP_PROP_FPS),
      "duration", round(cap.get(cv2.CAP_PROP_FRAME_COUNT) / FPS, 1), "s")
