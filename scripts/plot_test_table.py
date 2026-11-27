"""test 셋 결과 표 이미지 -> results/test_metrics_table.png"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs/compare/main/test_metrics.csv"
OUT = ROOT / "results/test_metrics_table.png"

COLS = [("precision", "Precision"), ("recall", "Recall"), ("mAP50", "mAP50"), ("mAP50-95", "mAP50-95"),
        ("AP50_weeds", "AP50 (잡초)"), ("AP50_maize", "AP50 (옥수수)")]
LABEL = {"yolov8s": "YOLOv8s", "yolo11s": "YOLO11s", "yolo26s": "YOLO26s"}
SURFACE, INK, HEAD_BG, LINE, BEST_BG = "#fcfcfb", "#0b0b0b", "#e8eef8", "#d6d5d0", "#fff4d6"

plt.rcParams["font.family"] = "Malgun Gothic"

rows = list(csv.DictReader(SRC.open(encoding="utf-8-sig")))
cells = [[LABEL.get(r["model"], r["model"])] + [f"{float(r[k]):.4f}" for k, _ in COLS] for r in rows]
best = {j: max(range(len(rows)), key=lambda i: float(rows[i][k])) for j, (k, _) in enumerate(COLS)}

fig, ax = plt.subplots(figsize=(10, 1.9), dpi=170, facecolor=SURFACE)
ax.axis("off")
tbl = ax.table(cellText=cells, colLabels=["모델"] + [n for _, n in COLS], loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
tbl.scale(1, 2.0)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor(LINE)
    cell.set_text_props(color=INK)
    if r == 0:
        cell.set_facecolor(HEAD_BG)
        cell.set_text_props(weight="bold", color=INK)
    else:
        cell.set_facecolor(SURFACE)
        if c == 0:
            cell.set_text_props(weight="bold")
        elif best[c - 1] == r - 1:  # 지표별 최고값 강조
            cell.set_facecolor(BEST_BG)
            cell.set_text_props(weight="bold")

fig.tight_layout()
fig.savefig(OUT, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.1)
print(f"saved: {OUT}")
