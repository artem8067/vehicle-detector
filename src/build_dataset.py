import csv, json, os, random, re, shutil, collections
import cv2
import numpy as np

CLIPS = ["trainA", "trainB", "trainC", "trainD"]
OUT = "data/dataset"
TILE = 640            
KEEP_EMPTY = 0.3      
VAL_PART = 0.2       
MIN_PREC = 0.8      
GRAY = (114, 114, 114)
random.seed(0)

zones = json.load(open("data/zones.json", encoding="utf-8"))
rows = collections.defaultdict(list)
for r in csv.DictReader(open("data/clean.csv", encoding="utf-8")):
    rows[(r["clip"], r["frame"])].append(r)

def key(r):
    return (r["frame"], r["cx"], r["cy"], r["w"], r["h"])

def read_review(clip):
    boxes = list(csv.DictReader(open(f"data/review_train/{clip}_boxes.csv", encoding="utf-8")))
    bad = set()
    for line in open(f"data/review_train/bad_{clip}.txt", encoding="utf-8"):
        m = re.match(r"(\d\d) (погані|нормальні):(.*)", line)
        if not m:
            continue
        p = int(m.group(1))
        ids = {int(x) for x in re.findall(r"\b\d+\b", m.group(3).split("[")[0])}
        page = set(range((p - 1) * 48, min(p * 48, len(boxes))))
        bad |= ids if m.group(2) == "погані" else page - ids
    verdict = {key(b): int(b["id"]) not in bad for b in boxes}
    frames = set(open(f"data/review_train/frames_{clip}.txt").read().split())
    single = sorted(((float(b["conf"]), verdict[key(b)]) for b in boxes if b["both_agree"] == "0"), reverse=True)
    thr, good = None, 0
    for i, (c, ok) in enumerate(single, 1):
        good += ok
        if good / i >= MIN_PREC and i >= 5:
            thr = c
    return frames, verdict, thr

for split in ("train", "val"):
    for d in ("images", "labels"):
        shutil.rmtree(f"{OUT}/{d}/{split}", ignore_errors=True)
        os.makedirs(f"{OUT}/{d}/{split}")

stats = collections.Counter()
for clip in CLIPS:
    reviewed, verdict, thr = read_review(clip)
    print(f"{clip}: поріг для рамок однієї моделі = {thr if thr is not None else 'немає (усі такі рамки ненадійні)'}")
    frames = sorted(f[:-4] for f in os.listdir(f"data/frames/{clip}") if f.endswith(".jpg"))
    n_val = max(1, round(len(frames) * VAL_PART))
    for fi, fr in enumerate(frames):
        split = "val" if fi >= len(frames) - n_val else "train"
        img = cv2.imread(f"data/frames/{clip}/{fr}.jpg")
        H, W = img.shape[:2]
        keep, mask = [], []
        for r in rows[(clip, fr)]:
            cx, cy, w, h = (float(r[k]) for k in ("cx", "cy", "w", "h"))
            b = [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
            if fr in reviewed and key(r) in verdict:          
                if verdict[key(r)]:
                    keep.append(b); stats["kept_review"] += 1
                else:                                         
                    stats["removed_review"] += 1
                continue
            if r["both_agree"] == "1":                        
                keep.append(b); stats["kept_agree"] += 1
            elif thr is not None and float(r["conf"]) >= thr:  
                keep.append(b); stats["kept_single_thr"] += 1
            else:                                             
                mask.append(b); stats["masked_uncertain"] += 1
        if clip in zones:                                     
            cv2.fillPoly(img, [np.array(zones[clip], np.int32)], GRAY)
            zone = np.array(zones[clip], np.int32)
            inside = [b for b in keep if cv2.pointPolygonTest(zone, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), False) >= 0]
            keep = [b for b in keep if b not in inside]
            stats["masked_zone"] += len(inside)
        for b in mask:
            pw, ph = (b[2] - b[0]) * 0.1, (b[3] - b[1]) * 0.1
            cv2.rectangle(img, (int(b[0] - pw), int(b[1] - ph)), (int(b[2] + pw), int(b[3] + ph)), GRAY, -1)

        xs = list(range(0, max(W - TILE, 0) + 1, TILE)); xs += [W - TILE] if xs[-1] != W - TILE else []
        ys = list(range(0, max(H - TILE, 0) + 1, TILE)); ys += [H - TILE] if ys[-1] != H - TILE else []
        for x0 in xs:
            for y0 in ys:
                tile = img[y0:y0 + TILE, x0:x0 + TILE].copy()
                lines = []
                for b in keep:
                    cb = [max(b[0], x0), max(b[1], y0), min(b[2], x0 + TILE), min(b[3], y0 + TILE)]
                    if cb[2] <= cb[0] or cb[3] <= cb[1]:
                        continue
                    frac = (cb[2] - cb[0]) * (cb[3] - cb[1]) / ((b[2] - b[0]) * (b[3] - b[1]))
                    if frac >= 0.5:                         
                        lines.append(f"0 {((cb[0] + cb[2]) / 2 - x0) / TILE:.6f} {((cb[1] + cb[3]) / 2 - y0) / TILE:.6f} "
                                     f"{(cb[2] - cb[0]) / TILE:.6f} {(cb[3] - cb[1]) / TILE:.6f}")
                    else:                                  
                        cv2.rectangle(tile, (int(cb[0] - x0), int(cb[1] - y0)), (int(cb[2] - x0), int(cb[3] - y0)), GRAY, -1)
                if not lines and random.random() > KEEP_EMPTY:
                    continue
                name = f"{clip}_{fr}_{x0}_{y0}"
                cv2.imwrite(f"{OUT}/images/{split}/{name}.jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 95])
                open(f"{OUT}/labels/{split}/{name}.txt", "w").write("\n".join(lines) + ("\n" if lines else ""))
                stats[f"tiles_{split}"] += 1
                stats[f"boxes_{split}"] += len(lines)

with open(f"{OUT}/data.yaml", "w") as f:
    f.write("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n")
print("\nрамки:")
print(f"  перевірені й нормальні:                 {stats['kept_review']}")
print(f"  перевірені й погані (прибрані):         {stats['removed_review']}")
print(f"  обидві моделі згодні (неперевірені):    {stats['kept_agree']}")
print(f"  одна модель, вище порогу:               {stats['kept_single_thr']}")
print(f"  одна модель, нижче порогу -> сірим:     {stats['masked_uncertain']}")
print(f"  у зоні trainA -> сірим:                 {stats['masked_zone']}")
print(f"шматків 640x640: train {stats['tiles_train']} (рамок {stats['boxes_train']}), "
      f"val {stats['tiles_val']} (рамок {stats['boxes_val']})")
print(f"-> {OUT}/data.yaml")
