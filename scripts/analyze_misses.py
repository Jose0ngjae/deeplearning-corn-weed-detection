"""모델이 잡초/옥수수를 못 잡는 이유 분석 (YOLOv8s, imgsz 640, conf 0.25).

1) 테스트셋: 정답 박스마다 '맞춤(IoU>=0.5) / 자리는 찾음(중심이 예측 박스 안) / 완전히 놓침' 으로 나누고
   크기, 이미지 해상도, 촬영일, 가장자리 걸침 여부별로 '완전히 놓침' 비율을 본다.
2) 08-02 영상: 탐지가 0 인 프레임과 정상 프레임의 밝기, 채도, 초록 비율, 선명도(라플라시안 분산) 비교
   + 예시 프레임 모음 그림.

출력 (results/misses/): miss_by_attr.csv, video_frame_stats.csv, miss_rate.png, video_fail_vs_ok.jpg
"""
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
Y = Path("D:/dataset/CornWeed/yolo")
OUT = ROOT / "results/misses"
W = ROOT / "runs/compare/main/yolov8s/weights/best.pt"
STEM = "Langsenkamp_210802_bonirob"
NAMES = {0: "잡초", 1: "옥수수"}
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})


def iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    i = np.clip(rb - lt, 0, None).prod(-1)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return i / (ar(a)[:, None] + ar(b)[None, :] - i + 1e-9)


def inside(pts, boxes):
    return ((pts[:, None, 0] >= boxes[None, :, 0]) & (pts[:, None, 0] <= boxes[None, :, 2]) &
            (pts[:, None, 1] >= boxes[None, :, 1]) & (pts[:, None, 1] <= boxes[None, :, 3])).any(1)


def frame_stats(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    b, g, r = [im[..., i].astype(float) for i in range(3)]
    exg = 2 * g - r - b  # Excess Green: 식물 픽셀 판별
    return {"밝기": float(hsv[..., 2].mean()), "채도": float(hsv[..., 1].mean()),
            "식물 픽셀 비율": float((exg > 20).mean()),
            "선명도": float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())}


def size_bin(s, c):
    edges = [0, 10, 20, 40, 80, 1e9] if c == 0 else [0, 80, 150, 250, 1e9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        if s < hi:
            return f"{int(lo)}~{int(hi)}px" if hi < 1e9 else f"{int(lo)}px 이상"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(W))

    # ---------- 1) 테스트셋 ----------
    recs = []  # (class, attr dict, status)
    for f in sorted((Y / "images/test").iterdir()):
        im = cv2.imread(str(f)); h, w = im.shape[:2]
        r = model.predict(im, imgsz=640, conf=0.25, verbose=False)[0]
        pb, pc = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
        pconf = r.boxes.conf.cpu().numpy()
        lbl = Y / "labels/test" / (f.stem + ".txt")
        lines = [l.split() for l in lbl.read_text().split("\n") if l.strip()] if lbl.exists() else []
        d = f.stem.split("_")[1]
        for c in (0, 1):
            g = np.array([[(float(p[1]) - float(p[3]) / 2) * w, (float(p[2]) - float(p[4]) / 2) * h,
                           (float(p[1]) + float(p[3]) / 2) * w, (float(p[2]) + float(p[4]) / 2) * h]
                          for p in lines if int(p[0]) == c]).reshape(-1, 4)
            if not len(g):
                continue
            b = pb[pc == c]; o = np.argsort(-pconf[pc == c]); b = b[o]
            used = np.zeros(len(g), bool)
            if len(b):
                M = iou(b, g)
                for i in range(len(b)):
                    cand = np.where(~used & (M[i] >= 0.5), M[i], -1); j = cand.argmax()
                    if cand[j] >= 0.5:
                        used[j] = True
                cov = inside((g[:, :2] + g[:, 2:]) / 2, b)
            else:
                cov = np.zeros(len(g), bool)
            for k, box in enumerate(g):
                s = float(np.sqrt((box[2] - box[0]) * (box[3] - box[1])))
                edge = box[0] <= 2 or box[1] <= 2 or box[2] >= w - 2 or box[3] >= h - 2
                st = "맞춤" if used[k] else ("자리는 찾음" if cov[k] else "완전히 놓침")
                recs.append((c, {"크기": size_bin(s, c), "해상도": f"{w}x{h}", "촬영일": f"{d[2:4]}/{d[4:6]}",
                                 "가장자리 걸침": "예" if edge else "아니오"}, st))

    rows = []
    for c in (0, 1):
        rc = [r for r in recs if r[0] == c]
        for attr in ("크기", "해상도", "촬영일", "가장자리 걸침"):
            vals = sorted({r[1][attr] for r in rc}, key=lambda v: (len(v), v) if attr == "크기" else v)
            if attr == "크기":
                vals = sorted(vals, key=lambda v: float(v.split("px")[0].split("~")[0]))
            for v in vals:
                sub = [r for r in rc if r[1][attr] == v]
                n = len(sub)
                rows.append({"클래스": NAMES[c], "속성": attr, "값": v, "정답 박스": n,
                             "맞춤": round(sum(r[2] == "맞춤" for r in sub) / n, 3),
                             "자리는 찾음": round(sum(r[2] == "자리는 찾음" for r in sub) / n, 3),
                             "완전히 놓침": round(sum(r[2] == "완전히 놓침" for r in sub) / n, 3)})
        n = len(rc)
        rows.append({"클래스": NAMES[c], "속성": "전체", "값": "-", "정답 박스": n,
                     **{k: round(sum(r[2] == k for r in rc) / n, 3) for k in ("맞춤", "자리는 찾음", "완전히 놓침")}})
    with (OUT / "miss_by_attr.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    for r in rows:
        print(r)

    # 크기별 완전히 놓친 비율 그림
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, c, col in zip(axes, (0, 1), ("#eb6834", "#2a78d6")):
        sr = [r for r in rows if r["클래스"] == NAMES[c] and r["속성"] == "크기"]
        b = ax.bar([r["값"] for r in sr], [r["완전히 놓침"] * 100 for r in sr], color=col)
        ax.bar_label(b, labels=[f"{r['완전히 놓침']:.1%}\n(n={r['정답 박스']:,})" for r in sr], padding=3, fontsize=9)
        ax.set_xlabel(f"{NAMES[c]} 박스 크기 (넓이의 제곱근)"); ax.set_ylabel("완전히 놓친 비율 (%)")
        ax.set_ylim(0, max(r["완전히 놓침"] for r in sr) * 135)
    fig.tight_layout(); fig.savefig(OUT / "miss_rate.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # ---------- 2) 08-02 영상 ----------
    with (ROOT / "results/video" / f"yolov8s_{STEM}" / "frames.csv").open(encoding="utf-8-sig") as fh:
        fr = list(csv.DictReader(fh))
    fail = np.array([int(r["n_weeds"]) == 0 or int(r["n_maize"]) == 0 for r in fr])
    cap = cv2.VideoCapture(str(Path("D:/dataset/CornWeed/video") / f"{STEM}.mp4"))
    stats, frames = [], {}
    i = 0
    while True:
        ok, im = cap.read()
        if not ok or i >= len(fail):
            break
        s = frame_stats(im); s["탐지 0"] = bool(fail[i]); s["frame"] = i
        s["잡초 수"] = int(fr[i]["n_weeds"]); s["옥수수 수"] = int(fr[i]["n_maize"])
        stats.append(s)
        if i % 10 == 0:
            frames[i] = im
        i += 1
    cap.release()
    with (OUT / "video_frame_stats.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(stats[0])); wr.writeheader(); wr.writerows(stats)
    print(f"\n영상 프레임 {len(stats)}, 탐지 0 프레임 {int(fail[:len(stats)].sum())}")
    for flag, name in ((True, "탐지 0"), (False, "정상")):
        sub = [s for s in stats if s["탐지 0"] == flag]
        print(name, len(sub), {k: round(float(np.median([s[k] for s in sub])), 3)
                               for k in ("밝기", "채도", "식물 픽셀 비율", "선명도", "잡초 수", "옥수수 수")})

    # 예시: 탐지 0 프레임 4장 / 정상 4장
    fk = [k for k in sorted(frames) if fail[k]]; okk = [k for k in sorted(frames) if not fail[k]]
    pick = lambda ks: [ks[int(t)] for t in np.linspace(0, len(ks) - 1, 4)] if ks else []
    def row(ks, label):
        ims = []
        for k in ks:
            im = cv2.resize(frames[k], (320, 240))
            cv2.putText(im, f"{label} #{k}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            ims.append(im)
        return np.hstack(ims)
    grid = np.vstack([row(pick(fk), "no det"), row(pick(okk), "ok")])
    cv2.imwrite(str(OUT / "video_fail_vs_ok.jpg"), grid)
    print("saved", OUT)


if __name__ == "__main__":
    main()
