"""추론 속도 비교 표 이미지 -> results/speed_table.png

results/speed_test.csv, results/speed_test_reversed.csv (측정 순서만 반대) 두 번의 평균.
FPS 는 평균 전체 시간에서 다시 계산한다 (1000 / total ms).
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRCS = [ROOT / "results/speed_test.csv", ROOT / "results/speed_test_reversed.csv"]
OUT = ROOT / "results/speed_table.png"

ORDER = [("yolov8s", "YOLOv8s"), ("yolo11s", "YOLO11s"), ("yolo26s", "YOLO26s")]
HEAD = ["모델", "파라미터 (M)", "전처리 (ms)", "추론 (ms)", "후처리 (ms)", "전체 (ms)", "FPS"]
SURFACE, INK, HEAD_BG, LINE, BEST_BG = "#fcfcfb", "#0b0b0b", "#e8eef8", "#d6d5d0", "#fff4d6"

plt.rcParams["font.family"] = "Malgun Gothic"

runs = [{r["model"]: r for r in csv.DictReader(p.open(encoding="utf-8-sig"))} for p in SRCS]


def avg(m, k):
    return sum(float(run[m][k]) for run in runs) / len(runs)


data = []
for m, label in ORDER:
    total = avg(m, "total(ms)")
    data.append([label, avg(m, "params(M)"), avg(m, "preprocess(ms)"), avg(m, "inference(ms)"),
                 avg(m, "postprocess(ms)"), total, 1000 / total])
cells = [[d[0], f"{d[1]:.2f}", f"{d[2]:.2f}", f"{d[3]:.2f}", f"{d[4]:.2f}", f"{d[5]:.2f}", f"{d[6]:.1f}"] for d in data]

# 지표별 최고값: 시간·파라미터는 작을수록, FPS 는 클수록 좋음
best = {}
for c in range(1, 7):
    vals = [d[c] for d in data]
    best[c] = vals.index(max(vals) if c == 6 else min(vals))

fig, ax = plt.subplots(figsize=(10, 1.9), dpi=170, facecolor=SURFACE)
ax.axis("off")
tbl = ax.table(cellText=cells, colLabels=HEAD, loc="center", cellLoc="center")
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
        elif best[c] == r - 1:
            cell.set_facecolor(BEST_BG)
            cell.set_text_props(weight="bold")

fig.tight_layout()
fig.savefig(OUT, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.1)
for row in cells:
    print(" | ".join(row))
print(f"saved: {OUT}")
