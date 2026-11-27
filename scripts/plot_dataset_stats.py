"""데이터셋 파악: 분할별 이미지 수, 해상도, 촬영일, 클래스별 박스 수, 박스 크기 분포.

출력 (results/dataset/):
  dataset_stats.csv          분할별 요약 표
  dataset_table.png          요약 표 그림
  class_box_counts.png       분할별 클래스 박스 수 막대그래프
  box_size_hist.png          클래스별 박스 크기(픽셀) 분포
"""
import csv
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
Y = Path("D:/dataset/CornWeed/yolo")
OUT = ROOT / "results/dataset"
SPLITS = [("train", "학습"), ("val", "검증"), ("test", "테스트")]
NAMES = {0: "잡초", 1: "옥수수"}
COL = {0: "#eb6834", 1: "#2a78d6"}
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, sizes = [], {0: [], 1: []}
    counts = {}
    for sp, ko in SPLITS:
        imgs = sorted((Y / "images" / sp).iterdir())
        res, date, cls, per_img, empty = Counter(), Counter(), Counter(), [], 0
        for f in imgs:
            h, w = cv2.imread(str(f)).shape[:2]
            res[f"{w}x{h}"] += 1
            d = f.stem.split("_")[1]
            date[f"{d[2:4]}/{d[4:6]}"] += 1
            lbl = Y / "labels" / sp / (f.stem + ".txt")
            lines = [l.split() for l in lbl.read_text().split("\n") if l.strip()] if lbl.exists() else []
            per_img.append(len(lines)); empty += not lines
            for p in lines:
                c = int(p[0]); cls[c] += 1
                if sp == "train":
                    sizes[c].append(np.sqrt(float(p[3]) * w * float(p[4]) * h))
        counts[ko] = cls
        rows.append({"분할": ko, "이미지": len(imgs),
                     "1280x720": res["1280x720"], "640x480": res["640x480"],
                     "촬영일": ", ".join(f"{k} {v}" for k, v in sorted(date.items())),
                     "잡초 박스": cls[0], "옥수수 박스": cls[1],
                     "이미지당 박스": round(float(np.mean(per_img)), 1), "라벨 없는 이미지": empty})
    with (OUT / "dataset_stats.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    for r in rows:
        print(r)

    # 표 그림 (촬영일은 날짜별 열로 나누고, 숫자는 천 단위 쉼표)
    cols = ["분할", "이미지", "1280x720", "640x480", "7월 22일", "7월 27일", "잡초 박스", "옥수수 박스", "이미지당 박스"]
    widths = [0.85, 0.95, 1.05, 1.05, 1.05, 1.05, 1.25, 1.35, 1.5]
    cell = []
    for r in rows:
        d = dict(x.split(" ") for x in r["촬영일"].split(", "))
        cell.append([r["분할"], f"{r['이미지']:,}", f"{r['1280x720']:,}", f"{r['640x480']:,}",
                     f"{int(d.get('07/22', 0)):,}", f"{int(d.get('07/27', 0)):,}",
                     f"{r['잡초 박스']:,}", f"{r['옥수수 박스']:,}", f"{r['이미지당 박스']}"])
    fig, ax = plt.subplots(figsize=(sum(widths) * 1.25, 2.4)); ax.axis("off")
    t = ax.table(cellText=cell, colLabels=cols, loc="center", cellLoc="center",
                 colWidths=[w / sum(widths) for w in widths])
    t.auto_set_font_size(False); t.set_fontsize(13); t.scale(1, 2.6)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor("#d9d8d3")
        if i == 0:
            c.set_facecolor("#efeee9"); c.set_text_props(weight="bold")
    fig.savefig(OUT / "dataset_table.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # 클래스별 박스 수
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(SPLITS)); wd = 0.36
    for k, c in enumerate((0, 1)):
        v = [counts[ko][c] for _, ko in SPLITS]
        b = ax.bar(x + (k - 0.5) * wd, v, wd, color=COL[c], label=NAMES[c])
        ax.bar_label(b, labels=[f"{n:,}" for n in v], padding=3, fontsize=10)
    ax.set_xticks(x, [ko for _, ko in SPLITS]); ax.set_ylabel("박스 수"); ax.set_xlabel("데이터 분할")
    ax.legend(frameon=False); ax.yaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    fig.savefig(OUT / "class_box_counts.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # 박스 크기 분포 (학습 셋, 박스 넓이의 제곱근 = 한 변 길이 픽셀)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bins = np.logspace(np.log10(3), np.log10(600), 50)
    for c in (0, 1):
        ax.hist(sizes[c], bins=bins, color=COL[c], alpha=0.75, label=f"{NAMES[c]} (중앙값 {np.median(sizes[c]):.0f}px)")
    ax.set_xscale("log"); ax.set_xlabel("박스 크기 (넓이의 제곱근, 픽셀)"); ax.set_ylabel("박스 수")
    ax.set_xticks([5, 10, 20, 50, 100, 200, 500], ["5", "10", "20", "50", "100", "200", "500"])
    ax.yaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    ax.legend(frameon=False)
    fig.savefig(OUT / "box_size_hist.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
