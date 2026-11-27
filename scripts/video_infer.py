"""하향식 영상(또는 연속 프레임 폴더)에 학습된 모델을 적용해 일반화 성능을 확인한다.

라벨이 없는 영상이므로 mAP 대신 아래를 기록한다.
  - 속도: 모델 시간(전처리+추론+후처리) FPS, 영상 읽기/그리기까지 포함한 파이프라인 FPS
  - 검출 결과: 프레임별 잡초/옥수수 개수, 평균 신뢰도
  - 시간적 안정성: 연속 프레임 사이 잡초 개수 변화량 (일반화가 나쁘면 검출이 깜빡이며 크게 출렁임)
결과 영상(박스 + 개수 + FPS 오버레이), 프레임별 CSV, 요약 txt 를 저장한다.

사용 예:
    python scripts/video_infer.py --weights runs/compare/main/yolov8s/weights/best.pt --source field.mp4
    # 학습에 없던 날짜(2021-08-02)의 연속 프레임을 영상처럼 사용
    python scripts/video_infer.py --weights ... --source D:/dataset/CornWeed/raw/maize_dataset/testing --pattern "Langsenkamp_210802_bonirob_*.png" --fps 10
"""
import argparse
import csv
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def frames_from(source: str, pattern: str):
    p = Path(source)
    if p.is_dir():
        files = sorted(p.glob(pattern))
        if not files:
            raise FileNotFoundError(f"no frames matching {pattern} in {p}")
        for f in files:
            yield f.name, cv2.imread(str(f))
    else:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise FileNotFoundError(p)
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield f"frame_{i:06d}", frame
            i += 1
        cap.release()


def source_fps(source: str, default: float) -> float:
    p = Path(source)
    if p.is_file():
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if fps and fps > 0:
            return fps
    return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="영상 파일 또는 연속 프레임 폴더")
    ap.add_argument("--pattern", default="*.png", help="폴더일 때 프레임 파일 패턴")
    ap.add_argument("--fps", type=float, default=10, help="폴더 입력일 때 출력 영상 FPS")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-frames", type=int, default=0, help="0 이면 전체")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--show", action="store_true", help="처리 중 창으로 보기")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: results/video/<모델>_<소스>)")
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = model.names
    model_name = Path(args.weights).parents[1].name if Path(args.weights).parent.name == "weights" else Path(args.weights).stem
    out_dir = Path(args.out) if args.out else ROOT / "results" / "video" / f"{model_name}_{Path(args.source).stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    kw = dict(imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)

    writer = None
    rows = []
    t_model, t_pipe = [], []
    for idx, (fid, frame) in enumerate(frames_from(args.source, args.pattern)):
        if args.max_frames and idx >= args.max_frames:
            break
        if idx == 0:
            for _ in range(args.warmup):  # GPU 워밍업
                model.predict(frame, **kw)
            h, w = frame.shape[:2]
            fps_out = source_fps(args.source, args.fps)
            writer = cv2.VideoWriter(str(out_dir / "result.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))

        t0 = time.perf_counter()
        r = model.predict(frame, **kw)[0]
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        ms_model = r.speed["preprocess"] + r.speed["inference"] + r.speed["postprocess"]

        row = {"frame": fid, "model_ms": round(ms_model, 2)}
        for cid, cname in names.items():
            m = cls == cid
            row[f"n_{cname}"] = int(m.sum())
            row[f"conf_{cname}"] = round(float(conf[m].mean()), 4) if m.any() else ""

        vis = r.plot(line_width=1, font_size=8, labels=False)
        info = "  ".join(f"{cname}: {row[f'n_{cname}']}" for cname in names.values())
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(vis, f"{model_name}  {info}  model {1000 / ms_model:.0f} FPS", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(vis)
        if args.show:
            cv2.imshow("weed detection", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        ms_pipe = (time.perf_counter() - t0) * 1000
        row["pipeline_ms"] = round(ms_pipe, 2)
        rows.append(row)
        t_model.append(ms_model)
        t_pipe.append(ms_pipe)

    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    if not rows:
        raise RuntimeError("처리된 프레임이 없음")

    with (out_dir / "frames.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    lines = [
        f"weights: {args.weights}",
        f"source: {args.source} ({len(rows)} frames)  imgsz={args.imgsz} conf={args.conf} device={args.device}",
        f"model FPS (pre+inf+post): {1000 / statistics.mean(t_model):.1f}  (mean {statistics.mean(t_model):.2f} ms)",
        f"pipeline FPS (incl. drawing/writing): {1000 / statistics.mean(t_pipe):.1f}",
    ]
    for cname in names.values():
        n = np.array([r[f"n_{cname}"] for r in rows])
        cf = [r[f"conf_{cname}"] for r in rows if r[f"conf_{cname}"] != ""]
        diff = np.abs(np.diff(n)) if len(n) > 1 else np.array([0])
        lines.append(
            f"{cname}: count/frame mean {n.mean():.1f} (std {n.std():.1f}, min {n.min()}, max {n.max()}), "
            f"frames with 0 = {(n == 0).sum()}, mean conf {np.mean(cf) if cf else 0:.3f}, "
            f"mean |frame-to-frame change| {diff.mean():.1f}"
        )
    summary = "\n".join(lines)
    (out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"\nsaved: {out_dir}")


if __name__ == "__main__":
    main()
