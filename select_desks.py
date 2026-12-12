"""
Alege interactiv persoanele urmarite: deseneaza cate un dreptunghi pe fiecare persoana
asezata la birou in primul cadru (ENTER/SPACE confirma fiecare, ESC termina).
Rezultatul se scrie in desks.json.

    python select_desks.py [--video video.mp4]
"""
import argparse
import json
import os

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--video", default=None, help="implicit: singurul .mp4 din folder")
ap.add_argument("--out", default="desks.json")
args = ap.parse_args()
if args.video is None:
    vids = sorted(f for f in os.listdir(".") if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")))
    assert len(vids) == 1, f"Specifica video-ul cu --video (gasite: {vids})"
    args.video = vids[0]

cap = cv2.VideoCapture(args.video)
ok, frame = cap.read()
cap.release()
assert ok, "Nu pot citi video-ul"

scale = 1280 / frame.shape[1]  # fereastra ~1280px latime (video-urile mici sunt marite)
view = cv2.resize(frame, None, fx=scale, fy=scale)
rois = cv2.selectROIs("Selecteaza persoanele (ESC = gata)", view, showCrosshair=False)
cv2.destroyAllWindows()

desks = []
for i, (x, y, w, h) in enumerate(rois, 1):
    box = [int(x / scale), int(y / scale), int((x + w) / scale), int((y + h) / scale)]
    desks.append({"name": f"P{i}", "seat": box})

with open(args.out, "w", encoding="utf-8") as f:
    json.dump({"reference_frame": 0, "desks": desks}, f, indent=2)
print(f"{len(desks)} birouri salvate in {args.out}")
