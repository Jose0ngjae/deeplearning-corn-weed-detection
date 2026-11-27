"""YOLOv8s 구조 개념도 (Backbone - Neck - Head). 출력: results/yolov8s_architecture.png"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.facecolor": "#fcfcfb"})

C = {"in": ("#f1efe8", "#5f5e5a"), "bb": ("#e6f1fb", "#185fa5"), "nk": ("#fbeee4", "#b4541f"),
     "hd": ("#e1f5ee", "#0f6e56"), "out": ("#f1efe8", "#5f5e5a")}


def box(ax, x, y, w, h, kind, title, sub=""):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2 + (0.13 if sub else 0), title, ha="center", va="center", fontsize=12,
            weight="bold", color=ec)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=9.5, color=ec)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#888780", lw=1.2))


fig, ax = plt.subplots(figsize=(13, 5.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 5.2); ax.axis("off")

box(ax, 0.2, 2.1, 1.5, 1.0, "in", "입력 이미지", "640 x 640 x 3")
# Backbone
ax.text(3.15, 4.85, "Backbone (특징 추출)", ha="center", fontsize=12, color="#185fa5", weight="bold")
for i, (t, s) in enumerate([("Conv + C2f", "80x80 (작은 물체)"), ("Conv + C2f", "40x40 (중간 물체)"),
                            ("Conv + C2f + SPPF", "20x20 (큰 물체)")]):
    box(ax, 2.1, 3.6 - i * 1.4, 2.1, 0.9, "bb", t, s)
arrow(ax, 1.7, 2.6, 2.1, 4.05); arrow(ax, 3.15, 3.6, 3.15, 3.1); arrow(ax, 3.15, 2.2, 3.15, 1.7)
# Neck
ax.text(6.0, 4.85, "Neck (FPN + PAN)", ha="center", fontsize=12, color="#b4541f", weight="bold")
ax.add_patch(FancyBboxPatch((4.9, 0.8), 2.2, 3.7, boxstyle="round,pad=0.02,rounding_size=0.08",
                            fc=C["nk"][0], ec=C["nk"][1], lw=1.4))
ax.text(6.0, 3.75, "여러 크기 특징 결합", ha="center", fontsize=12, weight="bold", color="#b4541f")
ax.text(6.0, 2.95, "위→아래: 의미 정보 전달", ha="center", fontsize=9.5, color="#b4541f")
ax.text(6.0, 2.4, "아래→위: 위치 정보 전달", ha="center", fontsize=9.5, color="#b4541f")
ax.text(6.0, 1.85, "Upsample, Concat, C2f", ha="center", fontsize=9.5, color="#b4541f")
for y in (4.05, 2.65, 1.25):
    arrow(ax, 4.2, y, 4.9, y)
# Head
ax.text(8.9, 4.85, "Head (예측)", ha="center", fontsize=12, color="#0f6e56", weight="bold")
for i, s in enumerate(["80x80 격자", "40x40 격자", "20x20 격자"]):
    box(ax, 7.9, 3.6 - i * 1.4, 2.0, 0.9, "hd", "박스 + 클래스", s)
    arrow(ax, 7.1, 4.05 - i * 1.4, 7.9, 4.05 - i * 1.4)
ax.text(8.9, 0.35, "Anchor-free, 박스·클래스 분리 예측", ha="center", fontsize=9.5, color="#0f6e56")
# Output
box(ax, 10.6, 2.1, 2.2, 1.0, "out", "NMS 후처리", "겹치는 박스 정리")
for y in (4.05, 2.65, 1.25):
    arrow(ax, 9.9, y, 10.6, 2.6)
ax.text(11.7, 1.55, "→ 잡초 / 옥수수 박스", ha="center", fontsize=10.5, color="#5f5e5a")

fig.savefig(ROOT / "results/yolov8s_architecture.png", dpi=200, bbox_inches="tight")
print("saved")
