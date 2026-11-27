"""오류 예시 그림 (README·발표용): make_fp_gallery.py 가 만든 '정답 | 예측' 쌍 이미지를 골라 2열 격자로 붙인다.

  examples_fp.jpg   배경 오탐 6개 (results/fp_check_100): 위 두 줄 = 라벨에 빠진 실제 잡초, 아래 줄 = 확실한 오탐
  examples_loc.jpg  위치 어긋남 6개 (results/loc_check): 같은 잡초를 찾았지만 박스 크기·위치가 정답과 달라 IoU<0.5

각 쌍: 왼쪽 정답 라벨 (파랑 잡초, 초록 옥수수, 흰 점선 = 예측 박스 자리) / 오른쪽 예측 (빨강 = 해당 박스)
출력: results/weed_errors/
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/weed_errors"
SETS = {
    "examples_fp.jpg": ("results/fp_check_100", ["002", "013", "051", "093", "042", "069"]),
    "examples_loc.jpg": ("results/loc_check", ["03", "07", "12", "18", "21", "24"]),
}
W, GAP = 840, 12


def load(folder, num):
    f = next((ROOT / folder).glob(f"{num}_*.jpg"))
    im = cv2.imread(str(f)); s = W / im.shape[1]
    return cv2.resize(im, (W, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)


def main():
    for name, (folder, nums) in SETS.items():
        ims = [load(folder, n) for n in nums]
        H = max(i.shape[0] for i in ims)
        ims = [cv2.copyMakeBorder(i, 0, H - i.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in ims]
        vgap = np.full((H, GAP, 3), 255, np.uint8)
        rows = [np.hstack([ims[k], vgap, ims[k + 1]]) for k in range(0, len(ims), 2)]
        hgap = np.full((GAP, rows[0].shape[1], 3), 255, np.uint8)
        grid = rows[0]
        for r in rows[1:]:
            grid = np.vstack([grid, hgap, r])
        cv2.imwrite(str(OUT / name), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(name, grid.shape)


if __name__ == "__main__":
    main()
