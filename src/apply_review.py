import csv, json, os, sys, collections
import cv2
import numpy as np

CLIP = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/gt"
FRAMES = f"data/frames/{CLIP}"
FPS = 10

bad = {int(l) for l in open(f"data/tracks/bad_{CLIP}.txt", encoding="utf-8") if l.strip().isdigit()}
rows = [r for r in csv.DictReader(open(f"data/tracks/{CLIP}_tracks.csv", encoding="utf-8"))]
frames = sorted(f[:-4] for f in os.listdir(FRAMES) if f.endswith(".jpg"))
H, W = cv2.imread(f"{FRAMES}/{frames[0]}.jpg").shape[:2]
zones = json.load(open("data/zones.json", encoding="utf-8"))
zone = np.array(zones[CLIP], np.int32) if CLIP in zones else None

gt = [r for r in rows if int(r["track"]) not in bad]
by_frame = collections.defaultdict(list)
for r in gt:
    by_frame[r["frame"]].append(r)

os.makedirs(f"{OUT}/{CLIP}", exist_ok=True)
with open(f"{OUT}/{CLIP}_gt.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["frame", "x1", "y1", "x2", "y2", "interpolated", "ignored", "track"])
    for r in sorted(gt, key=lambda r: (r["frame"], int(r["track"]))):
        w.writerow([r["frame"], r["x1"], r["y1"], r["x2"], r["y2"], r["interpolated"], r["ignored"], r["track"]])
for fr in frames:
    with open(f"{OUT}/{CLIP}/{fr}.txt", "w") as f:
        for r in by_frame.get(fr, []):
            if r["ignored"] == "1":
                continue
            x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            f.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")

def n_csv(path):
    return sum(r["clip"] == CLIP for r in csv.DictReader(open(path, encoding="utf-8")))
live = [r for r in rows if r["ignored"] == "0"]
raw, clean = n_csv("data/auto_conf.csv"), n_csv("data/clean.csv")
rej = sum(int(r["track"]) in bad and r["interpolated"] == "0" for r in live)
added = sum(int(r["track"]) not in bad and r["interpolated"] == "1" for r in live)
kept = sum(int(r["track"]) not in bad and r["interpolated"] == "0" for r in live)
n_ign = sum(r["ignored"] == "1" and r["interpolated"] == "0" for r in rows)
final = sum(r["ignored"] == "0" for r in gt)
print(f"{CLIP}: рамок від моделей {raw}")
print(f"  - прибрано дедуплікацією (групи/шматки):       {raw - clean}")
print(f"  - у зоні ігнорування (не оцінюються):          {n_ign}")
print(f"  - прибрано вручну (погані треки):              {rej}")
print(f"  = лишилось рамок від моделей:                  {kept}")
print(f"  + додано (заповнені пропуски в треках):        {added}")
print(f"  = рамок в еталоні: {final} у {len(frames)} кадрах, треків {len({r['track'] for r in gt if r['ignored'] == '0'})}")

def inside(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    s = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / s if s > 0 else 0
dups = collections.Counter()
for fr, rs in by_frame.items():
    bs = [([float(r[k]) for k in ("x1", "y1", "x2", "y2")], int(r["track"])) for r in rs if r["ignored"] == "0"]
    for i in range(len(bs)):
        for j in range(i + 1, len(bs)):
            if inside(bs[i][0], bs[j][0]) > 0.7:
                dups[tuple(sorted((bs[i][1], bs[j][1])))] += 1
if dups:
    print("  УВАГА, рамки, що накладаються (пара треків: кадрів):", dict(dups))

scale = 1920 / max(H, W)                     
size = (int(W * scale), int(H * scale))
vw = cv2.VideoWriter(f"{OUT}/{CLIP}_review.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
for fr in frames:
    img = cv2.resize(cv2.imread(f"{FRAMES}/{fr}.jpg"), size, interpolation=cv2.INTER_AREA)
    if zone is not None:
        cv2.polylines(img, [(zone * scale).astype(np.int32)], True, (160, 160, 160), 2)
    for r in by_frame.get(fr, []):
        if r["ignored"] == "1":
            continue
        x1, y1, x2, y2 = (int(float(r[k]) * scale) for k in ("x1", "y1", "x2", "y2"))
        col = (0, 255, 255) if r["interpolated"] == "1" else (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, r["track"], (x1, y1 - 4), 0, 0.5, col, 1)
    cv2.rectangle(img, (0, 0), (190, 40), (0, 0, 0), -1)
    cv2.putText(img, f"frame {fr}", (8, 28), 0, 0.8, (255, 255, 255), 2)
    vw.write(img)
vw.release()
print(f"  відео: {OUT}/{CLIP}_review.mp4")
