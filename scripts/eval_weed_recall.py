"""잡초를 얼마나 잘 '발견'하는지 평가 (입력 크기 / 신뢰도 기준별, 재학습 없음).

지표 (잡초 클래스만, 해상도 그룹별):
  recall50   정답 잡초 중 IoU>=0.5 로 1:1 매칭된 비율 (mAP 와 같은 기준)
  coverage   정답 잡초 중 중심점이 어떤 예측 잡초 박스 안에 들어간 비율
             (덩어리/포기 단위가 달라도 '그 자리를 찾았는지'를 봄)
  pred_hit   예측 잡초 박스 중 중심점이 어떤 정답 잡초 박스 안에 있는 비율 (정밀도 대용, 낮으면 오탐 많음)
  boxes/img  이미지당 예측 잡초 박스 수,  ms  이미지당 처리 시간

출력: results/weed_recall/weed_recall.csv
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
Y = Path("D:/dataset/CornWeed/yolo")
WEED = 0


SPLIT = "test"


def load_gt(stem, w, h):
    p = Y / "labels" / SPLIT / (stem + ".txt")
    b = []
    if p.exists():
        for l in p.read_text().split("\n"):
            s = l.split()
            if len(s) >= 5 and int(s[0]) == WEED:
                cx, cy, bw, bh = map(float, s[1:5])
                b.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(b).reshape(-1, 4)


def iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def centers_in(pts, boxes):
    if len(boxes) == 0 or len(pts) == 0:
        return np.zeros(len(pts), bool)
    x, y = pts[:, 0:1], pts[:, 1:2]
    return ((x >= boxes[:, 0]) & (x <= boxes[:, 2]) & (y >= boxes[:, 1]) & (y <= boxes[:, 3])).any(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs/compare/main/yolov8s/weights/best.pt"))
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 960, 1280])
    ap.add_argument("--conf", type=float, nargs="+", default=[0.25, 0.15, 0.10])
    ap.add_argument("--split", default="test", help="test / val (학습 중간 점검은 val 로)")
    ap.add_argument("--tag", default=None, help="출력 파일 이름 (기본: 실험 폴더 이름)")
    args = ap.parse_args()
    global SPLIT
    SPLIT = args.split

    model = YOLO(args.weights)
    imgs = sorted((Y / "images" / SPLIT).iterdir())
    data = []
    for f in imgs:
        im = cv2.imread(str(f)); h, w = im.shape[:2]
        data.append((f, im, load_gt(f.stem, w, h), f"{w}x{h}"))
    groups = sorted({d[3] for d in data})

    rows = []
    for sz in args.imgsz:
        model.predict(data[0][1], imgsz=sz, conf=min(args.conf), verbose=False)  # warmup
        preds, ms = [], []
        for f, im, gt, g in data:
            r = model.predict(im, imgsz=sz, conf=min(args.conf), verbose=False)[0]
            ms.append(sum(r.speed.values()))
            k = r.boxes.cls.cpu().numpy() == WEED
            preds.append((r.boxes.xyxy.cpu().numpy()[k], r.boxes.conf.cpu().numpy()[k]))
        for cf in args.conf:
            for grp in groups + ["all"]:
                n_gt = tp = cov = n_pred = hit = 0; t = []
                for (f, im, gt, g), (pb, pc), m in zip(data, preds, ms):
                    if grp != "all" and g != grp:
                        continue
                    t.append(m)
                    order = np.argsort(-pc); pb, pc = pb[order][pc[order] >= cf], pc[order][pc[order] >= cf]
                    n_gt += len(gt); n_pred += len(pb)
                    if len(gt) and len(pb):
                        M = iou(pb, gt); used = np.zeros(len(gt), bool)
                        for i in range(len(pb)):  # 신뢰도 높은 순 greedy 매칭
                            j = np.where(~used & (M[i] >= 0.5), M[i], -1).argmax()
                            if M[i, j] >= 0.5 and not used[j]:
                                used[j] = True; tp += 1
                        cov += centers_in((gt[:, :2] + gt[:, 2:]) / 2, pb).sum()
                        hit += centers_in((pb[:, :2] + pb[:, 2:]) / 2, gt).sum()
                row = {"imgsz": sz, "conf": cf, "group": grp, "gt_weeds": n_gt,
                       "recall50": round(tp / max(n_gt, 1), 4), "coverage": round(cov / max(n_gt, 1), 4),
                       "pred_hit": round(hit / max(n_pred, 1), 4), "boxes/img": round(n_pred / len(t), 1),
                       "ms": round(float(np.mean(t)), 2)}
                print(row, flush=True)
                rows.append(row)

    out = ROOT / "results/weed_recall"; out.mkdir(parents=True, exist_ok=True)
    name = args.tag or f"{Path(args.weights).parents[2].name}_{SPLIT}"
    with (out / f"weed_recall_{name}.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("saved", out / f"weed_recall_{name}.csv")


if __name__ == "__main__":
    main()
