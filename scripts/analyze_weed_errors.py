"""잡초 AP 가 낮은 원인 분해 (YOLOv8s, 테스트셋, imgsz 640).

예측 잡초 박스를 신뢰도 높은 순으로 정답 잡초 박스와 IoU>=0.5 greedy 1:1 매칭한 뒤,
틀린 예측(FP)과 놓친 정답(FN)을 원인별로 나눈다.

FP 종류 (위에서부터 먼저 해당하는 것)
  중복         IoU>=0.5 인 정답이 있지만 이미 다른 예측이 가져감 (같은 잡초에 박스 2개 = 과다 감지)
  클래스 혼동  옥수수 정답과 IoU>=0.5
  단위 차이    정답 2개 이상의 중심을 감싸거나(덩어리로 예측), 예측의 80% 이상이 한 정답 박스 안(포기로 예측)
  위치 어긋남  잡초 정답과 IoU 0.1~0.5
  배경 오탐    잡초 정답과 IoU<0.1
FN 종류
  찾았지만 박스 다름  정답 중심이 어떤 예측 잡초 박스 안에 있음
  완전히 놓침          그렇지 않음

'이 FP 를 없애면 AP50' = 해당 종류 FP 만 빼고 다시 계산한 AP50 (그 원인이 깎는 몫).

출력 (results/weed_errors/): weed_error_breakdown.csv, ap_if_removed.csv, fp_types.png, ap_if_removed.png
"""
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
Y = Path("D:/dataset/CornWeed/yolo")
OUT = ROOT / "results/weed_errors"
W = ROOT / "runs/compare/main/yolov8s/weights/best.pt"
FP_TYPES = ["중복", "클래스 혼동", "단위 차이", "위치 어긋남", "배경 오탐"]
FN_TYPES = ["찾았지만 박스 다름", "완전히 놓침"]
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})


def load_gt(stem, w, h):
    p = Y / "labels/test" / (stem + ".txt")
    g = {0: [], 1: []}
    if p.exists():
        for l in p.read_text().split("\n"):
            s = l.split()
            if len(s) >= 5:
                cx, cy, bw, bh = map(float, s[1:5])
                g[int(s[0])].append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return {k: np.array(v).reshape(-1, 4) for k, v in g.items()}


def inter(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    return np.clip(rb - lt, 0, None).prod(-1)


def area(x):
    return (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])


def iou(a, b):
    i = inter(a, b)
    return i / (area(a)[:, None] + area(b)[None, :] - i + 1e-9)


def centers(x):
    return (x[:, :2] + x[:, 2:]) / 2


def inside(pts, boxes):  # [P, B] 점이 박스 안
    return ((pts[:, None, 0] >= boxes[None, :, 0]) & (pts[:, None, 0] <= boxes[None, :, 2]) &
            (pts[:, None, 1] >= boxes[None, :, 1]) & (pts[:, None, 1] <= boxes[None, :, 3]))


def classify(pb, gw, gm):
    """pb 는 신뢰도 내림차순. 각 예측의 종류('TP' 또는 FP 종류)와 정답 매칭 여부를 돌려줌."""
    kind = []
    used = np.zeros(len(gw), bool)
    M = iou(pb, gw) if len(gw) else np.zeros((len(pb), 0))
    Mm = iou(pb, gm) if len(gm) else np.zeros((len(pb), 0))
    if len(gw):
        cin = inside(centers(gw), pb).sum(0)  # 예측마다 감싸는 정답 중심 수
        frac_in = (inter(pb, gw) / (area(pb)[:, None] + 1e-9)).max(1)  # 예측이 한 정답 안에 들어간 비율
    for i in range(len(pb)):
        if len(gw):
            cand = np.where(~used & (M[i] >= 0.5), M[i], -1)
            j = cand.argmax()
            if cand[j] >= 0.5:
                used[j] = True; kind.append("TP"); continue
            if M[i].max() >= 0.5:
                kind.append("중복"); continue
        if len(gm) and Mm[i].max() >= 0.5:
            kind.append("클래스 혼동"); continue
        if len(gw) and (cin[i] >= 2 or frac_in[i] >= 0.8):
            kind.append("단위 차이"); continue
        mx = M[i].max() if len(gw) else 0
        kind.append("위치 어긋남" if mx >= 0.1 else "배경 오탐")
    return kind, used


def ap(tp, conf, n_gt):
    """Ultralytics 와 같은 101점 보간 AP."""
    o = np.argsort(-conf); tp = tp[o]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / max(n_gt, 1); pre = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[1.0], pre, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(W))
    allk, allc, n_gt = [], [], 0
    fn25 = dict.fromkeys(FN_TYPES, 0)
    imgs = sorted((Y / "images/test").iterdir())
    for f in imgs:
        im = cv2.imread(str(f)); h, w = im.shape[:2]
        g = load_gt(f.stem, w, h)
        r = model.predict(im, imgsz=640, conf=0.001, iou=0.7, max_det=300, verbose=False)[0]
        k = r.boxes.cls.cpu().numpy() == 0
        pb, pc = r.boxes.xyxy.cpu().numpy()[k], r.boxes.conf.cpu().numpy()[k]
        o = np.argsort(-pc); pb, pc = pb[o], pc[o]
        kind, _ = classify(pb, g[0], g[1])
        allk += kind; allc.append(pc); n_gt += len(g[0])
        # conf 0.25 기준 FN 분류 (매칭을 0.25 이상 예측만으로 다시)
        s = pc >= 0.25
        _, used = classify(pb[s], g[0], g[1])
        if len(g[0]):
            miss = g[0][~used]
            cov = inside(centers(miss), pb[s]).any(1) if s.any() else np.zeros(len(miss), bool)
            fn25["찾았지만 박스 다름"] += int(cov.sum()); fn25["완전히 놓침"] += int((~cov).sum())
    kind = np.array(allk); conf = np.concatenate(allc)
    tp = (kind == "TP").astype(float)

    rows = []
    for th in (0.001, 0.25, 0.5):
        s = conf >= th
        row = {"conf 이상": th, "예측 잡초 박스": int(s.sum()), "정답 매칭(TP)": int((kind[s] == "TP").sum())}
        for t in FP_TYPES:
            row[t] = int((kind[s] == t).sum())
        rows.append(row)
    for r in rows:
        print(r)
    print("정답 잡초", n_gt, "| conf 0.25 FN", fn25)

    base = ap(tp, conf, n_gt)
    abl = [{"제거한 오류": "없음 (현재)", "AP50": round(base, 4), "상승": 0.0}]
    for t in FP_TYPES:
        keep = kind != t
        a = ap(tp[keep], conf[keep], n_gt)
        abl.append({"제거한 오류": t, "AP50": round(a, 4), "상승": round(a - base, 4)})
    keep = kind == "TP"
    a = ap(tp[keep], conf[keep], n_gt)
    abl.append({"제거한 오류": "FP 전부 (남는 건 놓친 잡초)", "AP50": round(a, 4), "상승": round(a - base, 4)})
    for r in abl:
        print(r)

    with (OUT / "weed_error_breakdown.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]) + ["정답 잡초"] + FN_TYPES); wr.writeheader()
        for r in rows:
            wr.writerow({**r, "정답 잡초": n_gt, **(fn25 if r["conf 이상"] == 0.25 else {})})
    with (OUT / "ap_if_removed.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(abl[0])); wr.writeheader(); wr.writerows(abl)

    # FP 종류 구성 (conf 0.25)
    r25 = rows[1]
    cols = ["#eb6834", "#9b59b6", "#e3a21a", "#2a78d6", "#7a7974"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    v = [r25[t] for t in FP_TYPES]
    b = ax.barh(FP_TYPES[::-1], v[::-1], color=cols[::-1])
    tot = sum(v)
    ax.bar_label(b, labels=[f"{n:,} ({n / tot:.0%})" for n in v[::-1]], padding=4, fontsize=10)
    ax.set_xlabel("틀린 예측 박스 수 (conf ≥ 0.25)"); ax.set_xlim(0, max(v) * 1.3)
    ax.xaxis.set_major_formatter(lambda x, _: f"{int(x):,}")
    fig.savefig(OUT / "fp_types.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # 오류 종류별로 없앴을 때 AP50
    fig, ax = plt.subplots(figsize=(7, 3.8))
    lab = [r["제거한 오류"] for r in abl[1:]][::-1]; up = [r["상승"] for r in abl[1:]][::-1]
    b = ax.barh(lab, up, color=["#5f5e5a"] + cols[::-1])
    ax.bar_label(b, labels=[f"+{u:.3f}" for u in up], padding=4, fontsize=10)
    ax.set_xlabel(f"없앴을 때 잡초 AP50 상승 (현재 {base:.3f})"); ax.set_xlim(0, max(up) * 1.25)
    fig.savefig(OUT / "ap_if_removed.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
