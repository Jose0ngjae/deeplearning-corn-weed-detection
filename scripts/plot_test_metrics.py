"""test 셋 정확도 3개 모델 비교 막대그래프 -> results/test_accuracy_comparison.png"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs/compare/main/test_metrics.csv"
OUT = ROOT / "results/test_accuracy_comparison.png"

METRICS = [("mAP50", "mAP50"), ("mAP50-95", "mAP50-95")]
LABEL = {"yolov8s": "YOLOv8s", "yolo11s": "YOLO11s", "yolo26s": "YOLO26s"}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # 범주형 고정 순서 1~3
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

rows = list(csv.DictReader(SRC.open(encoding="utf-8-sig")))
x = np.arange(len(METRICS))
gap = 0.02
w = (0.78 - gap * 2) / len(rows)

fig, ax = plt.subplots(figsize=(8, 5.4), dpi=150, facecolor=SURFACE)
ax.set_facecolor(SURFACE)
for i, (r, c) in enumerate(zip(rows, COLORS)):
    vals = [float(r[k]) for k, _ in METRICS]
    pos = x - 0.39 + w / 2 + i * (w + gap)
    ax.bar(pos, vals, w, color=c, label=LABEL.get(r["model"], r["model"]), zorder=3)
    for p, v in zip(pos, vals):
        ax.text(p, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=10, color=INK2)

ax.set_xticks(x, [n for _, n in METRICS], fontsize=12, color=INK)
ax.set_ylabel("Test mAP", color=INK2, fontsize=12)
ax.set_ylim(0, 1.0)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.tick_params(axis="y", colors=INK2, labelsize=10, length=0)
ax.tick_params(axis="x", length=0)
ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(INK2)
ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=10.5, labelcolor=INK)

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor=SURFACE)
print(f"saved: {OUT}")
