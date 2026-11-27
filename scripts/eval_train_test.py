"""세 모델의 best.pt 를 학습(train) / 검증(val) / 테스트(test) 셋에서 각각 평가 (과적합 확인용).

출력: results/train_val_test_metrics.csv, results/train_val_test_table.png
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = str(ROOT / "data/cornweed.yaml")
MODELS = [("yolov8s", "YOLOv8s"), ("yolo11s", "YOLO11s"), ("yolo26s", "YOLO26s")]
SPLITS = [("train", "학습"), ("val", "검증"), ("test", "테스트")]
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.facecolor": "#fcfcfb"})


def main():
    rows = []
    for m, label in MODELS:
        model = YOLO(str(ROOT / "runs/compare/main" / m / "weights/best.pt"))
        for sp, ko in SPLITS:
            met = model.val(data=DATA, split=sp, imgsz=640, batch=16, plots=False, verbose=False,
                            project=str(ROOT / "runs/tmp"), name="tvt", exist_ok=True)
            r = {"모델": label, "데이터": ko, "Precision": round(float(met.box.mp), 3),
                 "Recall": round(float(met.box.mr), 3), "mAP50": round(float(met.box.map50), 3),
                 "mAP50-95": round(float(met.box.map), 3)}
            for j, c in enumerate(met.box.ap_class_index):
                r[f"AP50 {'잡초' if int(c) == 0 else '옥수수'}"] = round(float(met.box.ap50[j]), 3)
            print(r, flush=True)
            rows.append(r)
    out = ROOT / "results/train_val_test_metrics.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

    cols = list(rows[0])
    fig, ax = plt.subplots(figsize=(11, 3.6)); ax.axis("off")
    t = ax.table(cellText=[[str(r[c]) for c in cols] for r in rows], colLabels=cols, loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(11); t.scale(1, 1.6)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("#d9d8d3")
        if i == 0:
            cell.set_facecolor("#efeee9"); cell.set_text_props(weight="bold")
        elif rows[i - 1]["데이터"] == "테스트":
            cell.set_facecolor("#fff4d6")
    fig.savefig(ROOT / "results/train_val_test_table.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
