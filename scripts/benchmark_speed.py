"""YOLOv8s / YOLO11s / YOLO26s 추론 속도 비교.

전처리 + 추론 + 후처리(NMS 포함) 시간을 모두 측정한다.
YOLO26은 NMS가 없으므로 추론 시간만 비교하면 불공정하기 때문이다.

사용 예:
    python scripts/benchmark_speed.py                          # 샘플 이미지로 측정
    python scripts/benchmark_speed.py --source data/test/images --weights runs/.../best.pt ...
"""
import argparse
import csv
import statistics
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils import ASSETS

DEFAULT_WEIGHTS = ["yolov8s.pt", "yolo11s.pt", "yolo26s.pt"]


def collect_images(source: str | None) -> list[str]:
    if source is None:
        return [str(ASSETS / "bus.jpg"), str(ASSETS / "zidane.jpg")]
    p = Path(source)
    if p.is_file():
        return [str(p)]
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(str(f) for f in p.iterdir() if f.suffix.lower() in exts)


def benchmark(weights: str, images: list[str], imgsz: int, warmup: int, runs: int, device: str, half: bool):
    model = YOLO(weights)
    kw = dict(imgsz=imgsz, device=device, verbose=False)
    if half:
        kw["half"] = True

    for i in range(warmup):  # GPU 워밍업 (cuDNN 튜닝, 메모리 할당)
        model.predict(images[i % len(images)], **kw)

    pre, inf, post = [], [], []
    for i in range(runs):
        r = model.predict(images[i % len(images)], **kw)[0]
        pre.append(r.speed["preprocess"])
        inf.append(r.speed["inference"])
        post.append(r.speed["postprocess"])

    total = [a + b + c for a, b, c in zip(pre, inf, post)]
    params = sum(p.numel() for p in model.model.parameters()) / 1e6
    return {
        # runs/.../<model>/weights/best.pt 이면 <model> 이름을 쓴다
        "model": Path(weights).parents[1].name if Path(weights).parent.name == "weights" else Path(weights).stem,
        "params(M)": round(params, 2),
        "preprocess(ms)": round(statistics.mean(pre), 2),
        "inference(ms)": round(statistics.mean(inf), 2),
        "postprocess(ms)": round(statistics.mean(post), 2),
        "total(ms)": round(statistics.mean(total), 2),
        "total_std(ms)": round(statistics.stdev(total), 2),
        "FPS": round(1000 / statistics.mean(total), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", default=DEFAULT_WEIGHTS)
    ap.add_argument("--source", default=None, help="이미지 파일 또는 폴더 (기본: Ultralytics 샘플 이미지)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--half", action="store_true", help="FP16 추론")
    ap.add_argument("--out", default="results/speed.csv")
    args = ap.parse_args()

    images = collect_images(args.source)
    print(f"device={args.device} imgsz={args.imgsz} images={len(images)} warmup={args.warmup} runs={args.runs}")

    rows = []
    for w in args.weights:
        row = benchmark(w, images, args.imgsz, args.warmup, args.runs, args.device, args.half)
        rows.append(row)
        print(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + " | ".join(rows[0].keys()))
    for r in rows:
        print(" | ".join(str(v) for v in r.values()))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
