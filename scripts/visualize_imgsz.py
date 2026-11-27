"""입력 해상도 640 / 960 / 1280 모델을 같은 test 이미지에서 비교 (2x2: 정답, 640, 960, 1280).

잡초 박스 색:
  주황(얇게)   640 과 같이 찾은 박스
  초록(굵게)   640 은 못 찾았는데 이 모델이 새로 찾은 박스 중 정답과 맞는 것 (IoU>=0.5)
  보라(굵게)   새로 찾았지만 정답과 안 맞는 것 (오탐이거나 라벨 단위 차이)
  빨강(점선)   640 은 찾았는데 이 모델이 놓친 박스
옥수수 박스는 파랑.

출력: results/sample/imgsz_<이미지 이름>.jpg
사용 예:
    python scripts/visualize_imgsz.py --image D:/dataset/CornWeed/yolo/images/test/xxx.png
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
Y = Path("D:/dataset/CornWeed/yolo")
MODELS = [(640, "runs/compare/main"), (960, "runs/compare/img960"), (1280, "runs/compare/img1280")]
C_SAME, C_NEW_OK, C_NEW_BAD, C_LOST, C_MAIZE = (0, 140, 255), (0, 200, 0), (200, 0, 200), (0, 0, 255), (255, 160, 0)


def iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)


def read_gt(stem, w, h):
    out = []
    for l in (Y / "labels/test" / (stem + ".txt")).read_text().split("\n"):
        s = l.split()
        if len(s) >= 5:
            c, cx, cy, bw, bh = int(s[0]), *map(float, s[1:5])
            out.append((c, [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
    return out


def dashed(img, b, col, t):
    x1, y1, x2, y2 = map(int, b)
    for (p, q) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
        n = max(1, int(np.hypot(q[0] - p[0], q[1] - p[1]) // 8))
        for i in range(0, n, 2):
            a = (int(p[0] + (q[0] - p[0]) * i / n), int(p[1] + (q[1] - p[1]) * i / n))
            c = (int(p[0] + (q[0] - p[0]) * (i + 1) / n), int(p[1] + (q[1] - p[1]) * (i + 1) / n))
            cv2.line(img, a, c, col, t)


def header(vis, text, t):
    bar = int(34 * t)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], bar), (0, 0, 0), -1)
    cv2.putText(vis, text, (8, int(bar * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * t, (255, 255, 255), 2 * t, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    p = Path(args.image)
    img = cv2.imread(str(p)); h, w = img.shape[:2]
    t = max(1, round(w / 640))
    gt = read_gt(p.stem, w, h)
    gtw = np.array([b for c, b in gt if c == 0]).reshape(-1, 4)

    preds = {}
    for sz, run in MODELS:
        r = YOLO(str(ROOT / run / "yolov8s/weights/best.pt")).predict(img, imgsz=sz, conf=args.conf, verbose=False)[0]
        cls = r.boxes.cls.cpu().numpy().astype(int); xy = r.boxes.xyxy.cpu().numpy()
        preds[sz] = (xy[cls == 0], xy[cls == 1])

    g = img.copy()
    for c, b in gt:
        cv2.rectangle(g, tuple(map(int, b[:2])), tuple(map(int, b[2:])), C_SAME if c == 0 else C_MAIZE, t)
    header(g, f"Ground truth  weeds {len(gtw)}  maize {len(gt) - len(gtw)}", t)
    panels = [g]

    base = preds[640][0]
    for sz, _ in MODELS:
        wb, mb = preds[sz]
        v = img.copy()
        for b in mb:
            cv2.rectangle(v, tuple(map(int, b[:2])), tuple(map(int, b[2:])), C_MAIZE, t)
        tp = (iou(wb, gtw).max(1) >= 0.5) if len(gtw) else np.zeros(len(wb), bool)
        if sz == 640:
            for b in wb:
                cv2.rectangle(v, tuple(map(int, b[:2])), tuple(map(int, b[2:])), C_SAME, t)
            txt = f"640   weeds {len(wb)}  correct {tp.sum()}"
        else:
            M = iou(wb, base)
            new = M.max(1) < 0.5 if len(base) else np.ones(len(wb), bool)
            lost = M.max(0) < 0.5 if len(wb) else np.ones(len(base), bool)
            for b, n, ok in zip(wb, new, tp):
                col, th = (C_SAME, t) if not n else ((C_NEW_OK if ok else C_NEW_BAD), t + 2)
                cv2.rectangle(v, tuple(map(int, b[:2])), tuple(map(int, b[2:])), col, th)
            for b in base[lost]:
                dashed(v, b, C_LOST, t + 1)
            txt = (f"{sz}  weeds {len(wb)}  correct {tp.sum()}  new {new.sum()} (ok {(new & tp).sum()})  "
                   f"lost {lost.sum()}")
        header(v, txt, t)
        panels.append(v)

    gap = 8
    white = lambda s: np.full(s, 255, np.uint8)
    top = np.hstack([panels[0], white((h, gap, 3)), panels[1]])
    bot = np.hstack([panels[2], white((h, gap, 3)), panels[3]])
    grid = np.vstack([top, white((gap, top.shape[1], 3)), bot])
    out = ROOT / "results/sample" / f"imgsz_{p.stem}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", out)


if __name__ == "__main__":
    main()
