"""연속 프레임 이미지를 순서대로 이어 붙여 mp4 영상으로 만든다.

기본값: CornWeed 의 학습에 쓰지 않은 2021-08-02 BoniRob 세션 (1,510 프레임, 640x480)
-> 같은 밭·같은 카메라, 다른 날짜에 대한 일반화(2단계) 평가용 하향식 영상.

사용 예:
    python scripts/make_video.py
    python scripts/make_video.py --pattern "Langsenkamp_210727_bonirob_*.png" --out D:/dataset/CornWeed/video/0727.mp4
"""
import argparse
import re
from pathlib import Path

import cv2


def frame_no(p: Path) -> int:
    m = re.search(r"_(\d+)\.\w+$", p.name)
    return int(m.group(1)) if m else -1


def open_writer(path: Path, fps: float, size):
    for codec in ("avc1", "mp4v"):  # H.264 우선, 안 되면 MPEG-4
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if w.isOpened():
            return w, codec
        w.release()
    raise RuntimeError("VideoWriter 를 열 수 없음")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="D:/dataset/CornWeed/raw/maize_dataset/testing")
    ap.add_argument("--pattern", default="Langsenkamp_210802_bonirob_*.png")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--out", default="D:/dataset/CornWeed/video/Langsenkamp_210802_bonirob.mp4")
    args = ap.parse_args()

    files = sorted(Path(args.src).glob(args.pattern), key=frame_no)
    if not files:
        raise FileNotFoundError(f"{args.pattern} in {args.src}")
    nums = [frame_no(f) for f in files]
    gaps = sum(1 for a, b in zip(nums, nums[1:]) if b - a != 1)

    first = cv2.imread(str(files[0]))
    h, w = first.shape[:2]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, codec = open_writer(out, args.fps, (w, h))

    resized = 0
    for f in files:
        img = cv2.imread(str(f))
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
            resized += 1
        writer.write(img)
    writer.release()

    print(f"frames {len(files)} ({nums[0]}..{nums[-1]}, gaps {gaps}), {w}x{h}, {args.fps} fps, "
          f"{len(files) / args.fps:.1f} s, codec {codec}, resized {resized}")
    print(f"saved: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
