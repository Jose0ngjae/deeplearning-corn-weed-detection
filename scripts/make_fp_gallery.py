"""'배경 오탐' 으로 분류된 잡초 예측 박스를 정답 라벨과 나란히 잘라서 저장 (사람이 눈으로 확인용).

배경 오탐 = 잡초 정답 박스와 IoU<0.1, 덩어리/포기 단위 차이도 아님 (analyze_weed_errors.py 와 같은 기준).
테스트셋, YOLOv8s, imgsz 640, conf>=0.25. 이미지당 최대 1개씩 무작위 --n 개 (기본 50, 출력 폴더 --out).

각 그림: 왼쪽 = 정답 라벨 (파랑 잡초, 초록 옥수수, 흰 점선 = 오탐 박스 위치)
         오른쪽 = 같은 자리 예측 (빨강 = 확인할 오탐 박스, 주황 = 다른 잡초 예측)
출력: results/fp_check/NN_<이미지>.jpg, results/fp_check/index.csv (판정 칸은 직접 채우기)
--kind 로 다른 오류 종류도 같은 방식으로 뽑는다 (예: --kind "위치 어긋남" --out results/loc_check).
"""
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_weed_errors import classify, load_gt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
Y = Path("D:/dataset/CornWeed/yolo")
OUT = ROOT / "results/fp_check"
W = ROOT / "runs/compare/main/yolov8s/weights/best.pt"
N, CONF, PANEL = 50, 0.25, 420


def dashed(im, a, b, col):
    x1, y1 = a; x2, y2 = b
    for (p, q) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(int(np.hypot(q[0] - p[0], q[1] - p[1]) // 6), 1)
        for k in range(0, n, 2):
            s = (int(p[0] + (q[0] - p[0]) * k / n), int(p[1] + (q[1] - p[1]) * k / n))
            e = (int(p[0] + (q[0] - p[0]) * (k + 1) / n), int(p[1] + (q[1] - p[1]) * (k + 1) / n))
            cv2.line(im, s, e, col, 2)


def main():
    global N, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--kind", default="배경 오탐", help="배경 오탐 / 위치 어긋남 / 단위 차이 / 중복 / 클래스 혼동")
    a = ap.parse_args()
    N, OUT = a.n, Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.jpg"):
        old.unlink()
    model = YOLO(str(W))
    pool = []  # (path, fp box, conf, gt dict, other preds)
    for f in sorted((Y / "images/test").iterdir()):
        im = cv2.imread(str(f)); h, w = im.shape[:2]
        g = load_gt(f.stem, w, h)
        r = model.predict(im, imgsz=640, conf=CONF, verbose=False)[0]
        k = r.boxes.cls.cpu().numpy() == 0
        pb, pc = r.boxes.xyxy.cpu().numpy()[k], r.boxes.conf.cpu().numpy()[k]
        o = np.argsort(-pc); pb, pc = pb[o], pc[o]
        kind, _ = classify(pb, g[0], g[1])
        idx = [i for i, t in enumerate(kind) if t == a.kind]
        if idx:
            pool.append((f, idx, pb, pc, g))
    random.seed(0)
    pick = random.sample(pool, min(N, len(pool)))
    print(f"{a.kind} 이 있는 이미지 {len(pool)}장 중 {len(pick)}장 선택")

    rows = []
    for n, (f, idx, pb, pc, g) in enumerate(sorted(pick, key=lambda x: x[0].name), 1):
        i = random.choice(idx)
        im = cv2.imread(str(f)); h, w = im.shape[:2]
        x1, y1, x2, y2 = pb[i]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = max(60, 2.5 * max(x2 - x1, y2 - y1))  # 주변이 보이게 넉넉히
        X1, Y1 = int(max(0, cx - half)), int(max(0, cy - half))
        X2, Y2 = int(min(w, cx + half)), int(min(h, cy + half))
        s = PANEL / max(X2 - X1, Y2 - Y1)
        crop = cv2.resize(im[Y1:Y2, X1:X2], (int((X2 - X1) * s), int((Y2 - Y1) * s)), interpolation=cv2.INTER_CUBIC)
        T = lambda b: ((int((b[0] - X1) * s), int((b[1] - Y1) * s)), (int((b[2] - X1) * s), int((b[3] - Y1) * s)))
        left, right = crop.copy(), crop.copy()
        for c, col in ((0, (230, 140, 40)), (1, (60, 190, 60))):
            for b in g[c]:
                cv2.rectangle(left, *T(b), col, 2)
        dashed(left, *T(pb[i]), (255, 255, 255))
        for j, b in enumerate(pb):
            if j != i:
                cv2.rectangle(right, *T(b), (0, 140, 255), 1)
        cv2.rectangle(right, *T(pb[i]), (0, 0, 255), 3)
        bar = lambda t: cv2.putText(np.full((30, crop.shape[1], 3), 30, np.uint8), t, (8, 21),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        gap = np.full((crop.shape[0] + 30, 8, 3), 255, np.uint8)
        out = np.hstack([np.vstack([bar("GT label"), left]), gap,
                         np.vstack([bar(f"Pred  conf {pc[i]:.2f}"), right])])
        name = f"{n:03d}_{f.stem}.jpg" if N >= 100 else f"{n:02d}_{f.stem}.jpg"
        cv2.imwrite(str(OUT / name), out)
        rows.append({"번호": n, "파일": name, "원본 이미지": f.name, "conf": round(float(pc[i]), 3),
                     "박스 (x1,y1,x2,y2)": ",".join(str(int(v)) for v in pb[i]),
                     "판정 (잡초 / 아님 / 애매)": ""})
    with (OUT / "index.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("saved", OUT)


if __name__ == "__main__":
    main()
