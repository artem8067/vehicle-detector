
import csv, json, math, os, sys, glob, collections
import cv2
import numpy as np
from ultralytics import YOLO

CAR_M = 4.5       
HFOV = 75        
IOU = 0.5          
TILE, STEP = 640, 512   
GLOBAL = 1280      
LOW_CONF = 0.01  
BANDS = [("0-200 m", 0, 200), ("200-400 m", 200, 400)]
OUT = "outputs"


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def merge(boxes, conf):
    order = np.argsort(-conf)
    boxes, conf = boxes[order], conf[order]
    keep = []
    for i in range(len(boxes)):
        b = boxes[i]
        ok = True
        for j in keep:
            k = boxes[j]
            iw = max(0, min(b[2], k[2]) - max(b[0], k[0])); ih = max(0, min(b[3], k[3]) - max(b[1], k[1]))
            inter = iw * ih
            ab = (b[2] - b[0]) * (b[3] - b[1]); ak = (k[2] - k[0]) * (k[3] - k[1])
            if inter / (ab + ak - inter + 1e-9) > 0.5 or inter / (ab + 1e-9) > 0.7:
                ok = False
                break
        if ok:
            keep.append(i)
    return boxes[keep], conf[keep]


def predict_frame(model, img):
    H, W = img.shape[:2]
    xs = list(range(0, W - TILE + 1, STEP)); xs += [W - TILE] if xs[-1] != W - TILE else []
    ys = list(range(0, H - TILE + 1, STEP)); ys += [H - TILE] if ys[-1] != H - TILE else []
    pos = [(x, y) for x in xs for y in ys]
    boxes, confs = [], []
    for i in range(0, len(pos), 16):
        chunk = pos[i:i + 16]
        res = model.predict([img[y:y + TILE, x:x + TILE] for x, y in chunk], imgsz=TILE, conf=LOW_CONF,
                            verbose=False, max_det=300)
        for (x0, y0), r in zip(chunk, res):
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                if (b[0] < 3 and x0 > 0) or (b[1] < 3 and y0 > 0) or \
                   (b[2] > TILE - 3 and x0 + TILE < W) or (b[3] > TILE - 3 and y0 + TILE < H):
                    continue
                boxes.append(b + [x0, y0, x0, y0]); confs.append(c)
    r = model.predict(img, imgsz=GLOBAL, conf=LOW_CONF, verbose=False, max_det=300)[0]
    boxes += list(r.boxes.xyxy.cpu().numpy()); confs += list(r.boxes.conf.cpu().numpy())
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    return merge(np.array(boxes), np.array(confs))


def average_precision(confs, tp, n_gt):
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-np.array(confs))
    tp = np.array(tp, float)[order]
    rec = np.concatenate([[0], np.cumsum(tp) / n_gt, [1]])
    prec = np.concatenate([[1], np.cumsum(tp) / np.arange(1, len(tp) + 1), [0]])
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    return float(np.sum((rec[1:] - rec[:-1]) * prec[1:]))


def pick_conf(model):
    confs, tps, n_gt = [], [], 0
    imgs = sorted(glob.glob("data/dataset/images/val/*.jpg"))
    for i in range(0, len(imgs), 32):
        for path, r in zip(imgs[i:i + 32], model.predict(imgs[i:i + 32], imgsz=TILE, conf=LOW_CONF, verbose=False)):
            lab = path.replace("images", "labels")[:-4] + ".txt"
            g = np.array([[float(v) for v in l.split()[1:]] for l in open(lab) if l.strip()]).reshape(-1, 4) * TILE
            g = np.stack([g[:, 0] - g[:, 2] / 2, g[:, 1] - g[:, 3] / 2, g[:, 0] + g[:, 2] / 2, g[:, 1] + g[:, 3] / 2], 1)
            n_gt += len(g)
            p, c = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
            m = iou_matrix(p, g); used = set()
            for k in np.argsort(-c):
                j = int(np.argmax(m[k])) if len(g) else -1
                hit = j >= 0 and m[k, j] >= IOU and j not in used
                if hit:
                    used.add(j)
                confs.append(c[k]); tps.append(hit)
    confs, tps = np.array(confs), np.array(tps)
    best = (0, 0)
    for t in np.arange(0.05, 0.95, 0.01):
        tp = tps[confs >= t].sum(); fp = (~tps[confs >= t]).sum()
        f1 = 2 * tp / (2 * tp + fp + (n_gt - tp)) if n_gt else 0
        best = max(best, (f1, round(float(t), 2)))
    print(f"val: рамок еталону {n_gt}, найкращий F1 {best[0]:.3f} при порозі {best[1]}")
    print(f"-> використовуй цей поріг для eval і eval2: {best[1]}")


def evaluate(model, clip, thr, video):
    frames = sorted(f[:-4] for f in os.listdir(f"data/frames/{clip}") if f.endswith(".jpg"))
    H, W = cv2.imread(f"data/frames/{clip}/{frames[0]}.jpg").shape[:2]
    F = max(W, H) / 2 / math.tan(math.radians(HFOV / 2))      
    dist = lambda b: F * CAR_M / max(b[2] - b[0], b[3] - b[1], 1)
    def band(d):
        return next((name for name, lo, hi in BANDS if lo <= d < hi), None)
    cap = cv2.VideoCapture(f"data/videos/{clip}.mp4")
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    fps = len(frames) / duration
    zones = json.load(open("data/zones.json", encoding="utf-8"))
    zone = np.array(zones[clip], np.int32) if clip in zones else None

    gt = collections.defaultdict(list)
    for r in csv.DictReader(open(f"data/gt/{clip}_gt.csv", encoding="utf-8")):
        b = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
        gb = None if r["ignored"] == "1" else band(dist(b))      
        gt[r["frame"]].append((b, gb, int(r["track"])))

    os.makedirs(OUT, exist_ok=True)
    pred_csv = f"{OUT}/preds_{clip}.csv"
    if os.path.exists(pred_csv):                                
        preds = collections.defaultdict(list)
        for r in csv.DictReader(open(pred_csv)):
            preds[r["frame"]].append(([float(r[k]) for k in ("x1", "y1", "x2", "y2")], float(r["conf"])))
    else:
        preds = {}
        with open(pred_csv, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["frame", "x1", "y1", "x2", "y2", "conf"])
            for i, fr in enumerate(frames):
                b, c = predict_frame(model, cv2.imread(f"data/frames/{clip}/{fr}.jpg"))
                preds[fr] = list(zip(b.tolist(), c.tolist()))
                w.writerows([[fr, *[round(v, 1) for v in bb], round(cc, 4)] for bb, cc in preds[fr]])
                print(f"\r{clip}: кадр {i + 1}/{len(frames)}", end="")
        print()

    rec = []                       
    for fr in frames:
        g = gt.get(fr, []); p = preds.get(fr, [])
        m = iou_matrix(np.array([x[0] for x in p]).reshape(-1, 4), np.array([x[0] for x in g]).reshape(-1, 4))
        used = set()
        for k in sorted(range(len(p)), key=lambda k: -p[k][1]):
            b, c = p[k]
            cand = [j for j in range(len(g)) if j not in used and m[k, j] >= IOU]
            if cand:
                j = max(cand, key=lambda j: m[k, j]); used.add(j)
                if g[j][1] is not None:
                    rec.append((fr, c, g[j][1], True, g[j][2]))
                continue                                        
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if zone is not None and cv2.pointPolygonTest(zone, (cx, cy), False) >= 0:
                continue
            if band(dist(b)) is not None:
                rec.append((fr, c, band(dist(b)), False, None))

    result = {"clip": clip, "conf": thr, "duration_s": round(duration, 1), "bands": {}}
    for name, _, _ in BANDS:
        n_gt = sum(gb == name for fr in frames for _, gb, _ in gt.get(fr, []))
        rs = [x for x in rec if x[2] == name]
        tp = sum(x[3] for x in rs if x[1] >= thr); fp = sum(not x[3] for x in rs if x[1] >= thr)
        first, found = {}, {}
        for i, fr in enumerate(frames):
            for _, gb, t in gt.get(fr, []):
                if gb == name and t not in first:
                    first[t] = i
        for fr, c, b, ok, t in rs:
            if ok and c >= thr and t in first:
                found[t] = min(found.get(t, 10 ** 9), frames.index(fr))
        delays = [(found[t] - first[t]) / fps for t in first if t in found]
        result["bands"][name] = {
            "gt_boxes": n_gt, "tp": tp, "fp": fp,
            "detection_rate": round(tp / n_gt, 3) if n_gt else None,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "fp_per_min": round(fp / duration * 60, 1),
            "mAP50": round(average_precision([x[1] for x in rs], [x[3] for x in rs], n_gt), 3) if n_gt else None,
            "tracks": len(first), "tracks_detected": len(delays),
            "first_detection_median_s": round(float(np.median(delays)), 2) if delays else None,
        }
    json.dump(result, open(f"{OUT}/metrics_{clip}.json", "w"), indent=2)
    print(f"\n{clip} (поріг {thr}, {duration:.1f} с відео)")
    print(f"{'смуга':<10}{'еталон':>8}{'TP':>6}{'FP':>6}{'recall':>8}{'precision':>11}{'FP/хв':>8}{'mAP50':>7}"
          f"{'треків':>8}{'знайдено':>10}{'1-ше вияв., с':>15}")
    for name, v in result["bands"].items():
        f = lambda x: "-" if x is None else x
        print(f"{name:<10}{v['gt_boxes']:>8}{v['tp']:>6}{v['fp']:>6}{f(v['detection_rate']):>8}{f(v['precision']):>11}"
              f"{v['fp_per_min']:>8}{f(v['mAP50']):>7}{v['tracks']:>8}{v['tracks_detected']:>10}"
              f"{f(v['first_detection_median_s']):>15}")
    print(f"-> {OUT}/metrics_{clip}.json")
    if video:
        render(clip, frames, gt, preds, thr, zone, fps, lambda b: band(dist(b)))


def render(clip, frames, gt, preds, thr, zone, fps, band):
    first = cv2.imread(f"data/frames/{clip}/{frames[0]}.jpg")
    H, W = first.shape[:2]
    s = 1920 / max(H, W); size = (int(W * s), int(H * s))
    vw = cv2.VideoWriter(f"{OUT}/{clip}_pred.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    os.makedirs(f"{OUT}/{clip}_frames", exist_ok=True)
    for i, fr in enumerate(frames):
        img = cv2.resize(cv2.imread(f"data/frames/{clip}/{fr}.jpg"), size, interpolation=cv2.INTER_AREA)
        if zone is not None:
            cv2.polylines(img, [(zone * s).astype(np.int32)], True, (160, 160, 160), 2)
        g = gt.get(fr, []); p = [x for x in preds.get(fr, []) if x[1] >= thr]
        m = iou_matrix(np.array([x[0] for x in p]).reshape(-1, 4), np.array([x[0] for x in g]).reshape(-1, 4))
        hit_g = set(np.where(m.max(0) >= IOU)[0]) if len(p) and len(g) else set()
        for k, (b, c) in enumerate(p):
            ok = len(g) and m[k].max() >= IOU
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            skip = (zone is not None and cv2.pointPolygonTest(zone, (cx, cy), False) >= 0) or band(b) is None
            col = (0, 220, 0) if ok else (160, 160, 160) if skip else (0, 0, 255)   # сіра = не оцінюється
            x1, y1, x2, y2 = (int(v * s) for v in b)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, f"{c:.2f}", (x1, y1 - 4), 0, 0.5, col, 1)
        for j, (b, gb, _) in enumerate(g):
            if j not in hit_g and gb is not None:
                x1, y1, x2, y2 = (int(v * s) for v in b)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 120, 0), 2)
        cv2.rectangle(img, (0, 0), (200, 40), (0, 0, 0), -1)
        cv2.putText(img, f"frame {fr}", (8, 28), 0, 0.8, (255, 255, 255), 2)
        vw.write(img)
        if i % 30 == 0:
            cv2.imwrite(f"{OUT}/{clip}_frames/{fr}.jpg", img)
    vw.release()
    print(f"-> {OUT}/{clip}_pred.mp4, кадри в {OUT}/{clip}_frames/")


if __name__ == "__main__":
    mode, weights = sys.argv[1], sys.argv[2]
    model = YOLO(weights)
    if mode == "conf":
        pick_conf(model)
    else:
        evaluate(model, mode, float(sys.argv[3]), "--video" in sys.argv)
