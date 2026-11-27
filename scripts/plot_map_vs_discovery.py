"""mAP 지표와 '찾은 비율'을 한 그림에 (YOLOv8s, 테스트셋, imgsz 640).

엄격 → 느슨 순서
  AP50-95       IoU 0.5~0.95 평균 (박스 위치가 매우 정확해야 함)
  AP50          IoU 0.5 이상 1:1 매칭 기준
  찾은 비율     정답 중심이 같은 클래스 예측 박스 안에 들어간 비율 (conf 0.25 / 0.10)
보조 지표
  박스 적중률   예측 박스 중심이 같은 클래스 정답 박스 안에 있는 비율 (엉뚱한 곳에 친 박스가 적을수록 높음)

출력 (results/): map_vs_discovery.csv, map_vs_discovery.png
"""
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
Y = Path("D:/dataset/CornWeed/yolo")
W = ROOT / "runs/compare/main/yolov8s/weights/best.pt"
NAMES = {0: "잡초", 1: "옥수수"}
CONFS = (0.25, 0.10)
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})


def inside(pts, boxes):
    if not len(pts) or not len(boxes):
        return np.zeros(len(pts), bool)
    return ((pts[:, None, 0] >= boxes[None, :, 0]) & (pts[:, None, 0] <= boxes[None, :, 2]) &
            (pts[:, None, 1] >= boxes[None, :, 1]) & (pts[:, None, 1] <= boxes[None, :, 3])).any(1)


def main():
    model = YOLO(str(W))
    met = model.val(data=str(ROOT / "data/cornweed.yaml"), split="test", imgsz=640, batch=16, plots=False,
                    verbose=False, project=str(ROOT / "runs/tmp"), name="mvd", exist_ok=True)
    ap50 = {int(c): float(met.box.ap50[j]) for j, c in enumerate(met.box.ap_class_index)}
    ap = {int(c): float(met.box.ap[j]) for j, c in enumerate(met.box.ap_class_index)}

    n_gt = {0: 0, 1: 0}
    found = {(c, t): 0 for c in (0, 1) for t in CONFS}
    n_pred = dict.fromkeys(found, 0); hit = dict.fromkeys(found, 0)
    for f in sorted((Y / "images/test").iterdir()):
        im = cv2.imread(str(f)); h, w = im.shape[:2]
        r = model.predict(im, imgsz=640, conf=min(CONFS), verbose=False)[0]
        pb, pc, cf = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()
        lbl = Y / "labels/test" / (f.stem + ".txt")
        lines = [l.split() for l in lbl.read_text().split("\n") if l.strip()] if lbl.exists() else []
        for c in (0, 1):
            g = np.array([[(float(p[1]) - float(p[3]) / 2) * w, (float(p[2]) - float(p[4]) / 2) * h,
                           (float(p[1]) + float(p[3]) / 2) * w, (float(p[2]) + float(p[4]) / 2) * h]
                          for p in lines if int(p[0]) == c]).reshape(-1, 4)
            n_gt[c] += len(g)
            for t in CONFS:
                b = pb[(pc == c) & (cf >= t)]
                found[c, t] += int(inside((g[:, :2] + g[:, 2:]) / 2, b).sum())
                n_pred[c, t] += len(b); hit[c, t] += int(inside((b[:, :2] + b[:, 2:]) / 2, g).sum())

    rows = []
    for c in (0, 1):
        row = {"클래스": NAMES[c], "AP50-95": round(ap[c], 3), "AP50": round(ap50[c], 3)}
        for t in CONFS:
            row[f"찾은 비율 (conf {t:.2f})"] = round(found[c, t] / n_gt[c], 3)
            row[f"박스 적중률 (conf {t:.2f})"] = round(hit[c, t] / max(n_pred[c, t], 1), 3)
        rows.append(row)
        print(row)
    with (ROOT / "results/map_vs_discovery.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

    keys = ["AP50-95", "AP50", "찾은 비율 (conf 0.25)", "찾은 비율 (conf 0.10)"]
    labels = ["AP50-95", "AP50", "찾은 비율\n(conf 0.25)", "찾은 비율\n(conf 0.10)"]
    cols = {0: "#eb6834", 1: "#2a78d6"}
    x = np.arange(len(keys)); wd = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for k, r in enumerate(rows):
        v = [r[q] * 100 for q in keys]
        b = ax.bar(x + (k - 0.5) * wd, v, wd, color=cols[k], label=r["클래스"])
        ax.bar_label(b, labels=[f"{u:.1f}" for u in v], padding=3, fontsize=10)
    ax.axvline(1.5, color="#9a9893", lw=0.8, ls="--")
    ax.text(0.5, 106, "mAP 지표 (박스 정확도)", ha="center", fontsize=10.5, color="#5f5e5a")
    ax.text(2.5, 106, "위치를 찾았는가", ha="center", fontsize=10.5, color="#5f5e5a")
    ax.set_xticks(x, labels); ax.set_ylabel("%"); ax.set_ylim(0, 112)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93))
    fig.savefig(ROOT / "results/map_vs_discovery.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("saved")


if __name__ == "__main__":
    main()
