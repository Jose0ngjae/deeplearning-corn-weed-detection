"""시연용 영상 만들기: 08-02 영상에서 모델이 못 잡는 구간을 잘라낸다.

주의: 시연 전용이다. 성능 평가는 반드시 원본 전체 영상(1510프레임) 결과로 한다.

기준 (기존·파인튜닝 모델 중 하나라도 해당하면 제거):
  - 잡초 0개 또는 옥수수 0개인 프레임
  - 앞뒤 --pad 프레임까지 같이 제거 (갑자기 박스가 사라지는 장면 방지)
  - 남는 조각이 --min-keep 프레임보다 짧으면 그 조각도 제거 (너무 잘게 끊기지 않게)

출력 (results/demo/, 원본 파일은 건드리지 않음):
  <stem>_demo.mp4               - 박스 없는 원본 프레임만 (UI 에서 실시간 탐지 시연용)
  <stem>_demo_<모델>.mp4        - 기존 결과 영상에서 같은 구간만 잘라낸 것
  <stem>_demo_cuts.txt          - 잘라낸 구간 목록
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"yolov8s": "yolov8s", "yolov8s_aug": "yolov8s_aug"}


def read_fail(csv_path: Path) -> np.ndarray:
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return np.array([int(r["n_weeds"]) == 0 or int(r["n_maize"]) == 0 for r in rows])


def runs_of(mask: np.ndarray, value: bool):
    out, start = [], None
    for i, v in enumerate(list(mask) + [not value]):
        if v == value and start is None:
            start = i
        elif v != value and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def cut_video(src: Path, dst: Path, keep: np.ndarray):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    i = n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i < len(keep) and keep[i]:
            out.write(frame)
            n += 1
        i += 1
    cap.release()
    out.release()
    return n, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="Langsenkamp_210802_bonirob")
    ap.add_argument("--pad", type=int, default=15, help="실패 프레임 앞뒤로 같이 지울 프레임 수 (10fps 기준 1.5초)")
    ap.add_argument("--min-keep", type=int, default=50, help="이보다 짧은 남는 조각은 제거 (5초)")
    args = ap.parse_args()

    fails = [read_fail(ROOT / "results/video" / f"{m}_{args.stem}" / "frames.csv") for m in RUNS]
    n = min(len(f) for f in fails)
    fail = np.logical_or.reduce([f[:n] for f in fails])

    # 앞뒤 pad 만큼 확장
    drop = fail.copy()
    for i in np.flatnonzero(fail):
        drop[max(0, i - args.pad): i + args.pad + 1] = True
    keep = ~drop
    # 짧은 조각 제거
    for s, e in runs_of(keep, True):
        if e - s + 1 < args.min_keep:
            keep[s:e + 1] = False

    out_dir = ROOT / "results/demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    src = Path("D:/dataset/CornWeed/video") / f"{args.stem}.mp4"
    kept, fps = cut_video(src, out_dir / f"{args.stem}_demo.mp4", keep)
    for m in RUNS:
        cut_video(ROOT / "results/video" / f"{m}_{args.stem}" / "result.mp4",
                  out_dir / f"{args.stem}_demo_{m}.mp4", keep)

    cuts = runs_of(keep, False)
    lines = [f"source: {src} ({n} frames, {fps:g} fps)",
             f"rule: weeds==0 or maize==0 in yolov8s or yolov8s_aug, pad {args.pad}, min keep {args.min_keep}",
             f"kept {kept} frames ({kept / fps:.0f} s, {kept / n:.0%}), removed {n - kept} frames", "",
             "removed segments (frame index, 0-based):"]
    lines += [f"  {s:5d} - {e:5d}  ({(e - s + 1) / fps:5.1f} s)" for s, e in cuts]
    (out_dir / f"{args.stem}_demo_cuts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
