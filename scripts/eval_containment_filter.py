"""포함(containment) 후처리가 test 성능에 주는 영향 평가.

NMS 는 IoU 로만 중복을 지우므로, 큰 잡초 박스 안에 작은 잡초 박스가 들어 있는 경우(IoU 낮음)는 남는다.
정답 라벨에는 이런 경우가 0.2% 뿐이므로, 겹친 박스 중 하나를 지우는 후처리를 시험한다.
잡초(class 0)에만 적용 (옥수수는 정답 라벨에도 겹친 박스가 약 8% 있음).

변형:
  none            후처리 없음 (기준)
  nms_c{thr}      신뢰도 높은 순으로 보며, 이미 남긴 박스와 포함 비율 >= thr 이면 제거 (낮은 신뢰도 쪽 제거)
  inner_c{thr}    포함 비율 >= thr 이고 바깥 박스 신뢰도 >= 0.25 이면 안쪽(작은) 박스 제거
포함 비율 = 겹친 넓이 / 작은 박스 넓이

출력: results/label_check/containment_filter.csv
"""
import csv
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import val as dval

ROOT = Path(__file__).resolve().parents[1]
DATA = str(ROOT / "data/cornweed.yaml")
MODELS = [("yolov8s", "runs/compare/main/yolov8s/weights/best.pt"),
          ("yolov8s_aug", "runs/aug/yolov8s_aug/weights/best.pt")]
VARIANTS = ["none", "nms_c0.8", "nms_c0.9", "inner_c0.8", "inner_c0.9"]
OUTER_MIN_CONF = 0.25
WEED = 0


def containment(b: torch.Tensor) -> torch.Tensor:
    """(N,4) xyxy -> (N,N) 겹친 넓이 / 둘 중 작은 박스 넓이."""
    area = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    lt = torch.max(b[:, None, :2], b[None, :, :2])
    rb = torch.min(b[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    return inter / torch.min(area[:, None], area[None, :]).clamp(min=1e-9), area


def keep_mask(p: dict, mode: str) -> torch.Tensor:
    keep = torch.ones(len(p["conf"]), dtype=torch.bool, device=p["conf"].device)
    if mode == "none":
        return keep
    kind, thr = mode.split("_c")
    thr = float(thr)
    idx = torch.nonzero(p["cls"] == WEED).flatten()
    if len(idx) < 2:
        return keep
    c, area = containment(p["bboxes"][idx])
    conf = p["conf"][idx]
    c.fill_diagonal_(0)
    hit = c >= thr
    if kind == "nms":
        order = torch.argsort(conf, descending=True)
        kept = torch.zeros(len(idx), dtype=torch.bool, device=keep.device)
        for k in order.tolist():
            if not (hit[k] & kept).any():
                kept[k] = True
        keep[idx[~kept]] = False
    else:  # inner: j 가 i 를 품음 (j 가 더 큼) + j 신뢰도 >= OUTER_MIN_CONF -> i 제거
        bigger = area[None, :] > area[:, None]          # [i, j]: j 가 i 보다 큼
        strong = (conf >= OUTER_MIN_CONF)[None, :]
        drop = (hit & bigger & strong).any(1)
        keep[idx[drop]] = False
    return keep


def main():
    orig = dval.DetectionValidator.postprocess
    rows = []
    for name, w in MODELS:
        for mode in VARIANTS:
            def patched(self, preds, _mode=mode):
                out = orig(self, preds)
                return [{k: v[keep_mask(p, _mode)] for k, v in p.items()} for p in out]
            dval.DetectionValidator.postprocess = patched
            met = YOLO(str(ROOT / w)).val(data=DATA, split="test", imgsz=640, batch=16, plots=False,
                                          verbose=False, project=str(ROOT / "runs/tmp"), name="cf", exist_ok=True)
            row = {"model": name, "filter": mode, "precision": round(float(met.box.mp), 4),
                   "recall": round(float(met.box.mr), 4), "mAP50": round(float(met.box.map50), 4),
                   "mAP50-95": round(float(met.box.map), 4)}
            for j, c in enumerate(met.box.ap_class_index):
                row[f"AP50_{met.names[int(c)]}"] = round(float(met.box.ap50[j]), 4)
                row[f"AP50-95_{met.names[int(c)]}"] = round(float(met.box.maps[int(c)]), 4)
            print(row, flush=True)
            rows.append(row)
    dval.DetectionValidator.postprocess = orig

    out = ROOT / "results/label_check/containment_filter.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("saved", out)


if __name__ == "__main__":
    main()
