import csv, os, collections

SRC_CSV = "data/auto_conf.csv"
AUTO_DIR = "data/labels_auto"      
OUT_DIR = "data/labels_clean"
OUT_CSV = "data/clean.csv"
THR = 0.7

def xyxy(r):
    cx, cy, w, h = (float(r[k]) for k in ("cx", "cy", "w", "h"))
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])

def inside_ratio(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min(area(a), area(b))
    return iw * ih / smaller if smaller > 0 else 0

boxes = collections.defaultdict(list)
for r in csv.DictReader(open(SRC_CSV, encoding="utf-8")):
    boxes[(r["clip"], r["frame"])].append(r)

stats = collections.Counter()
out_rows = []
for clip in sorted(os.listdir(AUTO_DIR)):
    os.makedirs(f"{OUT_DIR}/{clip}", exist_ok=True)
    for fname in sorted(os.listdir(f"{AUTO_DIR}/{clip}")):
        frame = fname[:-4]
        rows = boxes[(clip, frame)]
        stats[clip, "before"] += len(rows)

        # 1) групові рамки
        xy = [xyxy(r) for r in rows]
        group = set()
        for i, big in enumerate(xy):
            inner = sum(1 for j, small in enumerate(xy)
                        if j != i and area(small) < 0.7 * area(big) and inside_ratio(big, small) > THR)
            if inner >= 2:
                group.add(i)
        stats[clip, "group"] += len(group)
        rows = [r for i, r in enumerate(rows) if i not in group]

        rows = sorted(rows, key=lambda r: (int(r["both_agree"]), float(r["conf"])), reverse=True)
        kept = []
        for r in rows:
            if any(inside_ratio(xyxy(r), xyxy(k)) > THR for k in kept):
                stats[clip, "dup"] += 1
            else:
                kept.append(r)

        with open(f"{OUT_DIR}/{clip}/{fname}", "w") as f:
            for r in kept:
                f.write(f"0 {r['cx']} {r['cy']} {r['w']} {r['h']}\n")
        out_rows += kept

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
    w.writeheader(); w.writerows(out_rows)

print(f"{'clip':8}{'було':>8}{'групових':>10}{'шматків':>9}{'лишилось':>10}")
for clip in sorted(os.listdir(AUTO_DIR)):
    b, g, d = stats[clip, "before"], stats[clip, "group"], stats[clip, "dup"]
    print(f"{clip:8}{b:8}{g:10}{d:9}{b - g - d:10}")