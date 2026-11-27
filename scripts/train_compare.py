"""YOLOv8s / YOLO11s / YOLO26s 를 동일 조건으로 CornWeed 에 전이학습하고 test 셋으로 평가한다.

공정한 비교를 위해 데이터 분할, imgsz, epochs, batch, optimizer, lr0, seed 를 모두 고정한다.
조기 종료(patience)는 기본적으로 끈다 → 세 모델 모두 같은 epoch 수만큼 학습.

사용 예:
    python scripts/train_compare.py                       # 기본 설정으로 3개 모델 학습
    python scripts/train_compare.py --epochs 1 --fraction 0.05 --name smoke   # 파이프라인 점검용
"""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["yolov8s", "yolo11s", "yolo26s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "cornweed.yaml"))
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--optimizer", default="AdamW")
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fraction", type=float, default=1.0, help="학습 데이터 사용 비율 (점검용)")
    ap.add_argument("--project", default=str(ROOT / "runs" / "compare"))
    ap.add_argument("--name", default="main", help="실험 이름 (runs/compare/<name>/<model>)")
    args = ap.parse_args()

    project = Path(args.project) / args.name
    rows = []
    for m in args.models:
        weights = ROOT / "weights" / f"{m}.pt"
        model = YOLO(str(weights) if weights.exists() else f"{m}.pt")  # COCO 사전학습 가중치
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            optimizer=args.optimizer,
            lr0=args.lr0,
            seed=args.seed,
            deterministic=True,
            patience=args.epochs,  # 조기 종료 비활성화
            workers=args.workers,
            fraction=args.fraction,
            project=str(project),
            name=m,
            exist_ok=True,
            plots=True,
        )

        # 학습된 best.pt 로 test 셋 평가 (val 셋은 모델 선택에 쓰였으므로 최종 성능은 test 로 보고)
        best = YOLO(str(project / m / "weights" / "best.pt"))
        met = best.val(data=args.data, split="test", imgsz=args.imgsz, batch=args.batch,
                       project=str(project), name=f"{m}_test", exist_ok=True, plots=True)
        row = {
            "model": m,
            "precision": round(float(met.box.mp), 4),
            "recall": round(float(met.box.mr), 4),
            "mAP50": round(float(met.box.map50), 4),
            "mAP50-95": round(float(met.box.map), 4),
        }
        for j, c in enumerate(met.box.ap_class_index):  # 클래스별 AP50
            row[f"AP50_{met.names[int(c)]}"] = round(float(met.box.ap50[j]), 4)
        rows.append(row)
        print(row)

    out = project / "test_metrics.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved: {out}")
    print("속도 측정:")
    print("  python scripts/benchmark_speed.py --weights "
          + " ".join(str(project / m / "weights" / "best.pt") for m in args.models)
          + " --source D:/dataset/CornWeed/yolo/images/test")


if __name__ == "__main__":
    main()
