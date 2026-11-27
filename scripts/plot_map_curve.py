"""epoch 별 val mAP50 변화 (3개 모델) -> results/val_mAP50_per_epoch.png

각 모델의 runs/compare/main/<모델>/results.csv 를 읽는다.
best.pt 가 저장된 epoch(val mAP50-95 최고점)을 점으로 표시한다.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/compare/main"
OUT = ROOT / "results/val_mAP50_per_epoch.png"

MODELS = [("yolov8s", "YOLOv8s", "#2a78d6"), ("yolo11s", "YOLO11s", "#eb6834"), ("yolo26s", "YOLO26s", "#1baf7a")]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def load(name):
    with (RUNS / name / "results.csv").open(encoding="utf-8-sig") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    ep = [int(float(r["epoch"])) for r in rows]
    m50 = [float(r["metrics/mAP50(B)"]) for r in rows]
    m5095 = [float(r["metrics/mAP50-95(B)"]) for r in rows]
    return ep, m50, m5095


fig, ax = plt.subplots(figsize=(11, 5.6), dpi=150, facecolor=SURFACE)
ax.set_facecolor(SURFACE)
summary, ends, allv = [], [], []
for name, label, c in MODELS:
    ep, m50, m5095 = load(name)
    allv += m50
    ax.plot(ep, m50, color=c, linewidth=2, label=label, zorder=3)
    b = max(range(len(ep)), key=lambda i: m5095[i])  # best.pt 기준 epoch
    ax.scatter(ep[b], m50[b], s=60, color=c, edgecolor=SURFACE, linewidth=2, zorder=4)
    summary.append(f"{label} {ep[b]}({m50[b]:.3f})")
    ends.append([m50[-1], label, ep[-1]])

lo, hi = min(allv), max(allv)
ax.set_ylim(lo - 0.01, hi + 0.01)
# 오른쪽 끝 직접 라벨: 서로 겹치지 않게 최소 간격 확보
min_gap = (hi - lo + 0.02) * 0.045
ends.sort()
for i in range(1, len(ends)):
    ends[i][0] = max(ends[i][0], ends[i - 1][0] + min_gap)
for y, label, e in ends:
    ax.text(e + 1.5, y, label, color=INK, fontsize=10, va="center")

ax.set_xlim(0, 112)
ax.set_xlabel("Epoch", color=INK2, fontsize=12)
ax.set_ylabel("Validation mAP50", color=INK2, fontsize=12)
ax.tick_params(colors=INK2, labelsize=10, length=0)
ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(INK2)
ax.legend(loc="lower right", ncol=3, frameon=False, fontsize=10.5, labelcolor=INK)

fig.tight_layout()
fig.savefig(OUT, facecolor=SURFACE)
print(f"saved: {OUT}  best epochs: {summary}")
