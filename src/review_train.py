
import csv, json, os, random, collections
import cv2
import numpy as np

N_FRAMES = {"trainA": 8, "trainB": 8, "trainC": 8, "trainD": 4}   
N_AGREE = 12                   
OUT = "data/review_train"
PAGE = 48
random.seed(0)                   

os.makedirs(OUT, exist_ok=True)
zones = json.load(open("data/zones.json", encoding="utf-8"))
rows = collections.defaultdict(list)
for r in csv.DictReader(open("data/clean.csv", encoding="utf-8")):
    rows[r["clip"]].append(r)

for clip, n in N_FRAMES.items():
    frames = sorted(f[:-4] for f in os.listdir(f"data/frames/{clip}") if f.endswith(".jpg"))
    pick = sorted({frames[i] for i in np.linspace(0, len(frames) - 1, n).round().astype(int)})
    H, W = cv2.imread(f"data/frames/{clip}/{pick[0]}.jpg").shape[:2]
    zone = np.array(zones[clip], np.int32) if clip in zones else None

    boxes = []
    for r in rows[clip]:
        if r["frame"] not in pick:
            continue
        cx, cy, w, h = (float(r[k]) for k in ("cx", "cy", "w", "h"))
        if zone is not None and cv2.pointPolygonTest(zone, (cx * W, cy * H), False) >= 0:
            continue            
        boxes.append(r)
    single = sorted((b for b in boxes if b["both_agree"] == "0"), key=lambda b: float(b["conf"]))
    agree = [b for b in boxes if b["both_agree"] == "1"]
    audit = random.sample(agree, min(N_AGREE, len(agree)))
    review = single + audit

    with open(f"{OUT}/{clip}_boxes.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "frame", "cx", "cy", "w", "h", "conf", "source", "both_agree"])
        for i, b in enumerate(review):
            wr.writerow([i, b["frame"], b["cx"], b["cy"], b["w"], b["h"], b["conf"], b["source"], b["both_agree"]])
    with open(f"{OUT}/frames_{clip}.txt", "w") as f:
        f.write("\n".join(pick) + "\n")

    pages = (len(review) + PAGE - 1) // PAGE
    cache = {}
    for p in range(pages):
        tiles = []
        for i in range(p * PAGE, min((p + 1) * PAGE, len(review))):
            b = review[i]
            if b["frame"] not in cache:
                cache = {b["frame"]: cv2.imread(f"data/frames/{clip}/{b['frame']}.jpg")}
            img = cache[b["frame"]]
            cx, cy, w, h = (float(b[k]) for k in ("cx", "cy", "w", "h"))
            x1, y1, x2, y2 = int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H)
            m = max(x2 - x1, y2 - y1, 30)
            X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
            vis = img[Y1:Y2, X1:X2].copy()
            col = (0, 200, 0) if b["both_agree"] == "1" else (0, 0, 255)   
            cv2.rectangle(vis, (x1 - X1, y1 - Y1), (x2 - X1, y2 - Y1), col, 2)
            vis = cv2.resize(vis, (200, 200))
            cv2.rectangle(vis, (0, 0), (200, 20), (0, 0, 0), -1)
            tag = "AG" if b["both_agree"] == "1" else ("W" if b["source"] == "world" else "Y")
            cv2.putText(vis, f"#{i} {tag} {float(b['conf']):.2f}", (3, 15), 0, 0.45, (255, 255, 255), 1)
            tiles.append(vis)
        while len(tiles) % 8:
            tiles.append(np.zeros((200, 200, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
        cv2.imwrite(f"{OUT}/gallery_{clip}_{p + 1:02d}.jpg", grid)

    tpl = f"{OUT}/bad_{clip}.txt"
    if not os.path.exists(tpl):  
        with open(tpl, "w", encoding="utf-8") as f:
            f.write(f"# {clip}: після двокрапки — номери. Слово 'погані' = перелічені погані, решта нормальні;\n"
                    f"# 'нормальні' = перелічені нормальні, решта погані; 'погані: усі' = уся сторінка погана.\n")
            for p in range(pages):
                f.write(f"{p + 1:02d} погані:\n")
    print(f"{clip}: кадрів {len(pick)}, рамок однієї моделі {len(single)}, контрольних погоджених {len(audit)}, "
          f"сторінок {pages}")
