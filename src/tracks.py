
import csv, json, os, sys, collections
import cv2
import numpy as np

CLIP = sys.argv[1]
CLEAN = "data/clean.csv"
FRAMES = f"data/frames/{CLIP}"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/tracks"
MAX_GAP = 5        
PAGE = 48          

os.makedirs(OUT, exist_ok=True)
zones = json.load(open("data/zones.json", encoding="utf-8"))
zone = np.array(zones[CLIP], np.int32) if CLIP in zones else None

frames = sorted(f[:-4] for f in os.listdir(FRAMES) if f.endswith(".jpg"))
H, W = cv2.imread(f"{FRAMES}/{frames[0]}.jpg").shape[:2]

dets = collections.defaultdict(list)
for r in csv.DictReader(open(CLEAN, encoding="utf-8")):
    if r["clip"] != CLIP:
        continue
    cx, cy, w, h = (float(r[k]) for k in ("cx", "cy", "w", "h"))
    box = np.array([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    dets[r["frame"]].append((box, int(r["both_agree"])))

def cost(pred, det):
    pw, ph = pred[2] - pred[0], pred[3] - pred[1]
    dw, dh = det[2] - det[0], det[3] - det[1]
    ratio = (dw * dh) / max(pw * ph, 1e-9)
    if not 0.4 < ratio < 2.5:
        return None
    dist = np.hypot((pred[0] + pred[2]) / 2 - (det[0] + det[2]) / 2, (pred[1] + pred[3]) / 2 - (det[1] + det[3]) / 2)
    return dist / max(pw, ph, dw, dh)

active, done = [], []
for fi, fr in enumerate(frames):
    ds = dets.get(fr, [])
    preds = [t["obs"][-1][1] + t["vel"] * (fi - t["obs"][-1][0]) for t in active]
    pairs = []
    for ti, p in enumerate(preds):
        gate = 0.8 if len(active[ti]["obs"]) > 1 else 1.6
        for di, d in enumerate(ds):
            c = cost(p, d[0])
            if c is not None and c < gate:
                pairs.append((c, ti, di))
    pairs.sort()
    used_t, used_d = set(), set()
    for s, ti, di in pairs:
        if ti in used_t or di in used_d:
            continue
        t = active[ti]
        last_i, last_b = t["obs"][-1]
        t["vel"] = 0.5 * t["vel"] + 0.5 * (ds[di][0] - last_b) / (fi - last_i)
        t["obs"].append((fi, ds[di][0]))
        t["agree"].append(ds[di][1])
        used_t.add(ti); used_d.add(di)
    for di, d in enumerate(ds):
        if di not in used_d:
            active.append({"obs": [(fi, d[0])], "agree": [d[1]], "vel": np.zeros(4)})
    still = []
    for t in active:
        (done if fi - t["obs"][-1][0] > MAX_GAP else still).append(t)
    active = still
tracks = done + active
tracks.sort(key=lambda t: t["obs"][0][0])

rows, summary = [], []
for tid, t in enumerate(tracks):
    filled = []
    for (i0, b0), (i1, b1) in zip(t["obs"], t["obs"][1:] + [t["obs"][-1]]):
        filled.append((i0, b0, 0))
        for k in range(i0 + 1, i1):                 
            a = (k - i0) / (i1 - i0)
            filled.append((k, b0 + a * (b1 - b0), 1))
    centers = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for _, b, _ in filled])
    mid = np.median(centers, axis=0)
    ignored = zone is not None and cv2.pointPolygonTest(zone, (float(mid[0]), float(mid[1])), False) >= 0
    for i, b, interp in filled:
        rows.append([tid, frames[i], *[round(float(v), 1) for v in b], interp, int(ignored)])
    summary.append({"id": tid, "start": frames[t["obs"][0][0]], "len": len(filled),
                    "interp": sum(x[2] for x in filled), "agree": round(float(np.mean(t["agree"])), 2),
                    "ignored": int(ignored), "mid": t["obs"][len(t["obs"]) // 2]})

with open(f"{OUT}/{CLIP}_tracks.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["track", "frame", "x1", "y1", "x2", "y2", "interpolated", "ignored"])
    w.writerows(rows)

review = sorted((s for s in summary if not s["ignored"]), key=lambda s: (s["agree"], s["len"]))
cache = {}
for p in range(0, len(review), PAGE):
    tiles = []
    for s in review[p:p + PAGE]:
        fi, b = s["mid"]
        if fi not in cache:
            cache = {fi: cv2.imread(f"{FRAMES}/{frames[fi]}.jpg")}
        img = cache[fi]
        x1, y1, x2, y2 = b.astype(int)
        m = max(x2 - x1, y2 - y1, 30)
        X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
        vis = img[Y1:Y2, X1:X2].copy()
        cv2.rectangle(vis, (x1 - X1, y1 - Y1), (x2 - X1, y2 - Y1), (0, 0, 255), 2)
        vis = cv2.resize(vis, (200, 200))
        cv2.rectangle(vis, (0, 0), (200, 20), (0, 0, 0), -1)
        cv2.putText(vis, f"#{s['id']} len{s['len']} ag{int(s['agree'] * 100)}%", (3, 15), 0, 0.45, (255, 255, 255), 1)
        tiles.append(vis)
    while len(tiles) % 8:
        tiles.append(np.zeros((200, 200, 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
    cv2.imwrite(f"{OUT}/gallery_{CLIP}_{p // PAGE + 1:02d}.jpg", grid)

n_ign = sum(s["ignored"] for s in summary)
lens = [s["len"] for s in summary if not s["ignored"]]
print(f"{CLIP}: треків {len(summary)} (у зоні ігнорування {n_ign}, на перевірку {len(review)})")
print(f"  довгих (10+ кадрів, 1+ с): {sum(l >= 10 for l in lens)}, середніх (2-9): {sum(2 <= l < 10 for l in lens)}, з одного кадру: {sum(l == 1 for l in lens)}")
print(f"  домальовано рамок у пропусках: {sum(s['interp'] for s in summary if not s['ignored'])}")
print(f"  сторінок галереї: {(len(review) + PAGE - 1) // PAGE}  ->  {OUT}/gallery_{CLIP}_XX.jpg")
