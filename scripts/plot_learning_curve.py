"""Learning curve: epoch 별 학습/검증 loss 와 검증 mAP (세 모델).

loss = box + cls + dfl (Ultralytics 가 기록한 세 loss 의 합)
점은 best.pt 가 저장된 epoch (검증 mAP50-95 최고).

출력 (results/learning_curve/):
  loss_<model>.png      한 모델의 학습 loss vs 검증 loss + 검증 mAP50-95
  val_loss_3models.png  세 모델의 검증 loss 비교
  best_epochs.csv       모델별 best epoch, 그때와 마지막 epoch 의 값
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/learning_curve"
MODELS = [("yolov8s", "YOLOv8s", "#2a78d6"), ("yolo11s", "YOLO11s", "#eb6834"), ("yolo26s", "YOLO26s", "#1baf7a")]
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})


def load(m):
    with (ROOT / "runs/compare/main" / m / "results.csv").open() as fh:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(fh)]
    g = lambda k: np.array([float(r[k]) for r in rows])
    third = "dfl_loss" if "train/dfl_loss" in rows[0] else "l1_loss"  # YOLO26 은 dfl 대신 l1 loss
    tr = g("train/box_loss") + g("train/cls_loss") + g(f"train/{third}")
    va = g("val/box_loss") + g("val/cls_loss") + g(f"val/{third}")
    va_common = g("val/box_loss") + g("val/cls_loss")  # 세 모델 공통 항목 (모델 간 비교용)
    return g("epoch").astype(int), tr, va, va_common, g("metrics/mAP50(B)"), g("metrics/mAP50-95(B)"), third


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    fig3, ax3 = plt.subplots(figsize=(7, 4.2))
    for m, label, col in MODELS:
        ep, tr, va, vac, m50, m5095, third = load(m)
        b = int(np.argmax(m5095))
        vmin = int(np.argmin(va))
        summary.append({"모델": label, "best epoch (mAP50-95 최고)": ep[b], "검증 loss 최소 epoch": ep[vmin],
                        "best 검증 mAP50": round(m50[b], 3), "best 검증 mAP50-95": round(m5095[b], 3),
                        "마지막 검증 mAP50-95": round(m5095[-1], 3),
                        "best 학습 loss": round(tr[b], 3), "best 검증 loss": round(va[b], 3),
                        "마지막 학습 loss": round(tr[-1], 3), "마지막 검증 loss": round(va[-1], 3)})

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
        a1.plot(ep, tr, color="#2a78d6", lw=1.8, label="학습 loss")
        a1.plot(ep, va, color="#eb6834", lw=1.8, label="검증 loss")
        a1.scatter([ep[b]], [va[b]], color="#eb6834", zorder=3, s=36)
        a1.axvline(ep[b], color="#9a9893", lw=0.8, ls="--")
        a1.set_xlabel("Epoch"); a1.set_ylabel(f"Loss (box + cls + {third.split('_')[0]})"); a1.legend(frameon=False)
        a2.plot(ep, m50, color="#2a78d6", lw=1.8, label="검증 mAP50")
        a2.plot(ep, m5095, color="#1baf7a", lw=1.8, label="검증 mAP50-95")
        a2.scatter([ep[b]], [m5095[b]], color="#1baf7a", zorder=3, s=36)
        a2.axvline(ep[b], color="#9a9893", lw=0.8, ls="--")
        a2.annotate(f"best {ep[b]} epoch", (ep[b], m5095[b]), xytext=(6, -16), textcoords="offset points",
                    fontsize=10, color="#5f5e5a")
        a2.set_xlabel("Epoch"); a2.set_ylabel("검증 mAP"); a2.legend(frameon=False, loc="lower right")
        fig.tight_layout(); fig.savefig(OUT / f"loss_{m}.png", dpi=200, bbox_inches="tight"); plt.close(fig)

        ax3.plot(ep, vac, color=col, lw=1.8, label=label)
        ax3.scatter([ep[b]], [vac[b]], color=col, zorder=3, s=30)
    ax3.set_xlabel("Epoch"); ax3.set_ylabel("검증 loss (box + cls)"); ax3.legend(frameon=False)
    fig3.savefig(OUT / "val_loss_3models.png", dpi=200, bbox_inches="tight"); plt.close(fig3)

    with (OUT / "best_epochs.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0])); wr.writeheader(); wr.writerows(summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
