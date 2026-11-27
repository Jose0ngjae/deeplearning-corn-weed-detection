"""YOLOv8s best.pt 에서 색상·밝기·기하 증강을 강화해 추가 학습(미세조정)한 뒤
test 셋과 하향식 영상(08-02, 07-27)으로 평가한다.

목적: 08-02 영상에서 놓친 장면(젖은 적갈색 흙, 과다 노출)에 대한 일반화 개선.
기존 결과(runs/compare/main)는 건드리지 않고 runs/aug/<name> 에 저장한다.

사용 예:
    python scripts/train_aug_finetune.py
    python scripts/train_aug_finetune.py --epochs 1 --fraction 0.05 --name smoke   # 점검용
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

# 기본값 대비 강화한 증강 (Ultralytics 기본: hsv_h 0.015, hsv_s 0.7, hsv_v 0.4, flipud 0, degrees 0)
AUG = dict(
    hsv_h=0.025,   # 색조: 흙 색 변화 (너무 크면 식물 초록색까지 바뀌므로 소폭만)
    hsv_s=0.8,     # 채도: 젖은 흙의 진한 색
    hsv_v=0.65,    # 밝기: 과다 노출 / 어두운 장면
    flipud=0.5,    # 상하 뒤집기: 하향식 영상은 위아래 구분 없음
    degrees=10.0,  # 회전: 진행 방향 틀어짐
)

VIDEOS = [
    ("D:/dataset/CornWeed/raw/maize_dataset/testing", "Langsenkamp_210802_bonirob_*.png", "Langsenkamp_210802_bonirob"),
    ("D:/dataset/CornWeed/raw/maize_dataset/testing", "Langsenkamp_210727_bonirob_*.png", "Langsenkamp_210727_bonirob_unlabeled"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs/compare/main/yolov8s/weights/best.pt"))
    ap.add_argument("--data", default=str(ROOT / "data/cornweed.yaml"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr0", type=float, default=0.0002, help="이미 학습된 가중치라 처음 학습(0.001)보다 낮게")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--name", default="yolov8s_aug")
    args = ap.parse_args()

    project = ROOT / "runs/aug"
    run = project / args.name
    print(f"start from: {args.weights}\naugmentation: {AUG}\nepochs {args.epochs}, lr0 {args.lr0}", flush=True)

    model = YOLO(args.weights)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=640, batch=args.batch,
        optimizer="AdamW", lr0=args.lr0, warmup_epochs=1, seed=args.seed, deterministic=True,
        patience=args.epochs, workers=8, fraction=args.fraction,
        project=str(project), name=args.name, exist_ok=True, plots=True, **AUG,
    )

    # test 셋 평가 (val 기준 best.pt)
    best_pt = run / "weights/best.pt"
    met = YOLO(str(best_pt)).val(data=args.data, split="test", imgsz=640, batch=args.batch,
                                 project=str(project), name=f"{args.name}_test", exist_ok=True, plots=True)
    row = {"model": args.name, "precision": round(float(met.box.mp), 4), "recall": round(float(met.box.mr), 4),
           "mAP50": round(float(met.box.map50), 4), "mAP50-95": round(float(met.box.map), 4)}
    for j, c in enumerate(met.box.ap_class_index):
        row[f"AP50_{met.names[int(c)]}"] = round(float(met.box.ap50[j]), 4)
    with (run / "test_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    print("TEST:", row, flush=True)

    # 하향식 영상 평가 (기존과 같은 스크립트·설정)
    if args.fraction >= 1.0:
        for src, pattern, stem in VIDEOS:
            subprocess.run([sys.executable, str(ROOT / "scripts/video_infer.py"), "--weights", str(best_pt),
                            "--source", src, "--pattern", pattern, "--fps", "10",
                            "--out", str(ROOT / "results/video" / f"{args.name}_{stem}")], check=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
