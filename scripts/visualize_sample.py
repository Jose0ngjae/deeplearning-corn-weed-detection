"""test 이미지 1장에 대해 정답 / 세 모델 예측을 크게 그린다.

출력 (results/sample/<이미지 이름>/):
  gt.jpg, yolov8s.jpg, yolo11s.jpg, yolo26s.jpg  - 각각 따로 한 장씩 (원본 해상도)
  compare.jpg                                     - 정답 + 세 모델을 2x2 로 붙인 비교 그림

사용 예:
    python scripts/visualize_sample.py                       # 박스 수가 중간쯤인 1280x720 test 이미지 자동 선택
    python scripts/visualize_sample.py --image D:/dataset/CornWeed/yolo/images/test/xxx.png
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
TEST = Path("D:/dataset/CornWeed/yolo")
MODELS = [("yolov8s", "YOLOv8s"), ("yolo11s", "YOLO11s"), ("yolo26s", "YOLO26s")]
COLORS = {0: (0, 90, 255), 1: (255, 160, 0)}  # BGR: 잡초 주황빨강, 옥수수 파랑
NAMES = {0: "weeds", 1: "maize"}


def read_gt(img_path: Path, w: int, h: int):
    lbl = TEST / "labels/test" / (img_path.stem + ".txt")
    boxes = []
    if lbl.exists():
        for line in lbl.read_text().split("\n"):
            p = line.split()
            if len(p) < 5:
                continue
            c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
            boxes.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def pick_image() -> Path:
    """1280x720 test 이미지 중 박스 수가 중앙값에 가장 가까운 것."""
    cands = []
    for img in sorted((TEST / "images/test").iterdir()):
        im = cv2.imread(str(img))
        if im is None or im.shape[:2] != (720, 1280):
            continue
        lbl = TEST / "labels/test" / (img.stem + ".txt")
        n = len([l for l in lbl.read_text().split("\n") if l.strip()]) if lbl.exists() else 0
        cands.append((n, img))
    if not cands:
        cands = [(0, sorted((TEST / "images/test").iterdir())[0])]
    med = sorted(n for n, _ in cands)[len(cands) // 2]
    return min(cands, key=lambda t: abs(t[0] - med))[1]


def draw(img, boxes, title):
    vis = img.copy()
    t = max(1, round(img.shape[1] / 640))
    for c, x1, y1, x2, y2 in boxes:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[c], t + 1)
    n_w = sum(1 for b in boxes if b[0] == 0)
    n_m = sum(1 for b in boxes if b[0] == 1)
    bar = int(36 * t)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], bar), (0, 0, 0), -1)
    cv2.putText(vis, f"{title}   weeds: {n_w}   maize: {n_m}", (10, int(bar * 0.72)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8 * t, (255, 255, 255), 2 * t, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    img_path = Path(args.image) if args.image else pick_image()
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    out = ROOT / "results/sample" / img_path.stem
    out.mkdir(parents=True, exist_ok=True)

    panels = [draw(img, read_gt(img_path, w, h), "Ground truth")]
    cv2.imwrite(str(out / "gt.jpg"), panels[0], [cv2.IMWRITE_JPEG_QUALITY, 95])
    for m, label in MODELS:
        model = YOLO(str(ROOT / "runs/compare/main" / m / "weights/best.pt"))
        r = model.predict(img, imgsz=640, conf=args.conf, verbose=False)[0]
        boxes = [(int(c), *xy) for c, xy in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist())]
        vis = draw(img, boxes, label)
        cv2.imwrite(str(out / f"{m}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 95])
        panels.append(vis)

    gap = 8
    white = lambda shape: np.full(shape, 255, np.uint8)
    top = np.hstack([panels[0], white((h, gap, 3)), panels[1]])
    bot = np.hstack([panels[2], white((h, gap, 3)), panels[3]])
    grid = np.vstack([top, white((gap, top.shape[1], 3)), bot])
    cv2.imwrite(str(out / "compare.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"image: {img_path.name} ({w}x{h})\nsaved: {out}")


if __name__ == "__main__":
    main()
