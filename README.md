# CornWeed 잡초·옥수수 탐지 (YOLOv8s)

농업 로봇이 위에서 내려다보며 찍은 옥수수밭 이미지에서 **잡초(weeds)와 옥수수(maize)를 찾는** 객체 탐지 모델입니다.
YOLOv8s / YOLO11s / YOLO26s 세 모델을 CornWeed 데이터셋으로 전이학습해 비교했고, 정확도는 비슷하면서 추론 속도가 가장 빠른 **YOLOv8s (입력 640)** 를 최종 모델로 골랐습니다.

> 딥러닝 캡스톤 기말과제 (2026)

## 결과 요약

| 항목 | 값 (테스트셋 712장) |
|---|---|
| 전체 mAP50 / mAP50-95 | 0.849 / 0.525 |
| 잡초 AP50 / 옥수수 AP50 | 0.753 / 0.945 |
| **잡초 위치를 찾은 비율** | **91.5%** (conf 0.25), **97.0%** (conf 0.10) |
| 추론 속도 (RTX 3090, 전처리+추론+후처리) | 8.25 ms / 장 (121.1 FPS) |

- 잡초의 mAP 는 낮게 나오지만, 실제로 잡초 위치는 91.5% 를 찾습니다. 모델이 정답 라벨보다 잡초를 더 세밀하게(포기 단위로) 찾고, 라벨에 빠진 잡초까지 찾기 때문에 mAP 계산에서 감점됩니다. → [결론](#8-결론)

## 데이터셋

[CornWeed (Zenodo 7961764)](https://zenodo.org/records/7961764), CC BY 4.0. 독일 Langsenkamp 옥수수밭, 2021-07-22 / 07-27 촬영.
데이터셋은 이 저장소에 포함되어 있지 않습니다.

| 분할 | 이미지 | 1280x720 | 640x480 | 잡초 박스 | 옥수수 박스 |
|---|---|---|---|---|---|
| train | 2,433 | 1,258 | 1,175 | 170,771 | 16,152 |
| val | 429 | 222 | 207 | 31,835 | 2,869 |
| test | 712 | 369 | 343 | 55,134 | 4,964 |

- test = 공식 valid 목록 (원 논문과 같은 평가 셋). val 은 공식 train 의 15% (해상도별 층화, seed 0).
- 라벨: YOLO 형식 `.txt` (클래스 0 = weeds, 1 = maize).
- 잡초 박스가 옥수수보다 약 10배 많고, 잡초 박스 크기 중앙값은 21px (옥수수 169px).

## 성능 평가 지표

- **IoU**: 모델이 예측한 박스와 정답 박스가 얼마나 겹치는지 나타내는 값 (0~1). 이 값으로 예측이 맞았는지(TP) 틀렸는지(FP) 판정하고, Precision 과 Recall 을 계산합니다.
- **AP**: 신뢰도 기준을 바꿔 가며 얻은 Precision–Recall 곡선의 면적입니다.
- **mAP**: 여러 클래스의 AP 평균입니다.
  - **mAP50**: IoU 0.5 를 기준으로 계산한 각 클래스 AP 의 평균
  - **mAP50-95**: IoU 0.5~0.95 까지 10개 기준으로 계산한 AP 의 평균

## 1. 전이학습과 모델 비교

YOLOv8s, YOLO11s, YOLO26s 를 COCO 사전학습 가중치에서 시작해 CornWeed 데이터셋으로 전이학습했습니다.
학습 중 각 모델의 mAP50 을 기준으로 정확도를 측정했고, 각 100 epoch 씩 학습한 뒤 가장 좋은 가중치(best.pt)로 test 를 진행했습니다.

- 공통 설정: AdamW, lr0 0.001, 100 epoch, imgsz 640, batch 16, seed 0
- 그래프와 표는 검증(val) 셋 기준이며, best epoch 는 검증 mAP50-95 가 가장 높은 epoch 입니다.

![epoch 별 검증 mAP50](results/val_mAP50_per_epoch.png)

| 모델 | best epoch | 검증 mAP50 |
|---|---|---|
| YOLO26s | 82 | 0.903 |
| YOLO11s | 72 | 0.901 |
| YOLOv8s | 62 | 0.897 |

## 2. test 결과

가장 좋은 성능을 기록한 가중치로 test 셋(712장)을 평가했습니다. 세 모델의 차이는 0.5%p 이내로 비슷했고, mAP50 은 **YOLOv8s 가 0.849 로 가장 높았습니다**.

| 모델 | Precision | Recall | mAP50 | mAP50-95 | AP50 잡초 | AP50 옥수수 |
|---|---|---|---|---|---|---|
| **YOLOv8s** | 0.841 | 0.813 | **0.849** | 0.525 | **0.753** | 0.945 |
| YOLO11s | 0.834 | 0.814 | 0.844 | 0.527 | 0.741 | 0.946 |
| YOLO26s | 0.840 | 0.812 | 0.844 | 0.527 | 0.736 | 0.952 |

![test mAP 비교](results/test_accuracy_comparison.png)

![정답과 세 모델 예측 비교](results/sample/Langsenkamp_210727_color_00094/compare.jpg)

## 3. 추론 속도 비교

test 712장으로 전처리 + 추론 + 후처리 시간을 측정했습니다 (두 번 측정한 평균, RTX 3090, batch 1).
추론 속도와 FPS 에서 가장 좋은 성능을 보인 **YOLOv8s 를 최종 모델로 결정**했습니다.

| 모델 | 파라미터 | 추론 (ms) | 전체 (ms) | FPS |
|---|---|---|---|---|
| **YOLOv8s** | 11.14M | **6.33** | **8.25** | **121.1** |
| YOLO11s | 9.43M | 7.19 | 9.09 | 110.1 |
| YOLO26s | 9.95M | 7.50 | 9.23 | 108.3 |

## 4. 실제 영상으로 성능 확인

전이학습한 YOLOv8s 를 학습에 쓰지 않은 다른 날짜(2021-08-02)의 연속 프레임 영상(1,510 프레임)에 적용해, 실제 영상에서의 성능을 확인했습니다.
영상은 정답 라벨이 없어 mAP 대신 탐지 결과를 직접 확인했습니다.

- 대부분의 구간에서는 잡초와 옥수수를 잘 찾았습니다.
- 1,510 프레임 중 144 프레임에서는 잡초나 옥수수가 하나도 탐지되지 않았습니다. 화면 위쪽이 과다 노출되고 흙 색이 보라색으로 틀어진 장면으로, 학습 데이터(7월)에 없던 촬영 조건입니다.

![탐지가 끊긴 프레임(위)과 정상 프레임(아래)](results/misses/video_fail_vs_ok.jpg)

## 5. 잡초를 찾은 비율과 mAP 가 차이 나는 이유

잡초의 AP50 은 75.3% 이지만, 정답 잡초 위치에 예측 박스가 있는 비율(찾은 비율)은 91.5% 입니다.
테스트셋의 정답 잡초 55,134개를 아래처럼 나눠 보면, 차이(13.9%p)는 모두 **자리는 맞지만 박스가 다른 경우**입니다.

| 결과 | 비율 | AP50 기준 | 찾은 비율 기준 |
|---|---|---|---|
| 박스까지 정답 | 77.6% | O | O |
| 자리는 맞는데 박스가 다름 | 13.9% | X | O |
| 아예 못 찾음 | 8.5% | X | X |

- 가장 큰 비율을 차지한 것은 자리는 맞지만 박스가 다른 경우입니다. 데이터셋에서는 잡초 덩어리 1개를 박스 1개로 쳤는데, 모델은 한 포기씩 박스를 쳐서 2~3개로 판단했습니다.
- 잡초 크기의 중앙값은 21px 로 너무 작아서, 몇 픽셀만 어긋나도 IoU 가 0.5 밑으로 떨어져 오답 처리됩니다.

![mAP 와 찾은 비율](results/map_vs_discovery.png)

## 6. 자리는 맞지만 박스가 다른 경우

정답 라벨은 잡초 덩어리를 기준으로 되어 있지만, 모델은 작은 잡초까지 학습해 덩어리가 아닌 포기 단위로 예측한 경우가 많았습니다.
아래 그림에서 왼쪽 정답은 잡초 박스 78개, 오른쪽 모델 예측은 193개입니다. 노란 박스 안의 빨간 박스가 같은 잡초를 덩어리와 포기로 한 번씩 잡은 경우입니다.

![정답 라벨과 모델 예측 비교](results/label_check/nested_gt_vs_pred.jpg)

같은 잡초를 찾았지만 박스 크기·위치가 정답과 달라 IoU 0.5 를 넘지 못한 예시입니다. 각 예시는 왼쪽이 정답 라벨(파랑 잡초, 초록 옥수수, 흰 점선 = 예측 박스 자리), 오른쪽이 모델 예측(빨강 = 해당 박스)입니다.

![위치 어긋남 예시](results/weed_errors/examples_loc.jpg)

## 7. 오탐으로 처리된 박스

잡초 정답이 없는 곳에 친 박스(배경 오탐)를 100개 뽑아 직접 확인해 보니, 절반 이상(52개)이 정답 라벨에는 없지만 모델이 실제 잡초를 찾은 것이었습니다.

| 판정 | 개수 |
|---|---|
| 정답 라벨에 빠진 실제 잡초 | 52 |
| 판단 애매 (흐리거나 가장자리에 걸림) | 41 |
| 확실한 오탐 (옥수수 잎, 흙) | 7 |

아래 예시에서 위 두 줄은 라벨에 빠진 실제 잡초를 모델이 찾은 경우, 아래 줄은 옥수수 잎을 잡초로 잡은 확실한 오탐입니다. (100개 전체: `results/fp_check_100/`)

![배경 오탐 예시](results/weed_errors/examples_fp.jpg)

## 8. 결론

**mAP 성능 감점의 이유**
- 정답 라벨과 단위가 다른 모델 예측 박스 (덩어리 ↔ 포기)
- 오탐으로 처리된 박스의 절반 이상(52%)이 라벨에 빠진 실제 잡초

**결론**
- 모델이 정답 라벨보다 잡초를 더 세밀하게 찾고, 라벨에 빠진 잡초까지 찾아서 mAP 성능이 실제보다 낮게 나옵니다. 잡초 위치를 찾는 비율로 보면 91.5% (conf 0.10 에서는 97.0%) 입니다.

## 추가로 진행한 실험

| 실험 | 결과 |
|---|---|
| learning curve, 과적합 확인 | YOLOv8s 는 62 epoch 에서 검증 최고점, train / val / test mAP50 = 0.929 / 0.898 / 0.849. 과적합 방지: 사전학습 가중치, mosaic 등 증강, weight decay 0.0005, 검증 최고 epoch 의 best.pt 사용 (`results/learning_curve/`, `results/train_val_test_table.png`) |
| 입력 해상도 960 / 1280 | test mAP50 0.849 (640) / 0.844 (960) / 0.847 (1280) 로 개선이 없고 속도만 느려져 640 유지 |
| 겹친 박스 제거 필터 | mAP 가 떨어지고 찾은 비율은 그대로여서 적용하지 않음 (`results/label_check/`) |
| 증강 강화 추가 학습 | 원본 모델보다 낫지 않아 원본 유지 (`runs/aug/`) |
| 놓치는 잡초의 크기 | 10px 미만 잡초 싹은 32% 를 놓침, 20px 이상은 약 5% (`results/misses/miss_rate.png`) |

## 한계와 향후 과제
- 학습 데이터가 2021년 7월의 이틀치뿐이라, 다른 날짜·조명에서는 탐지가 끊기는 구간이 있습니다 → 다른 날짜·지역·조명 데이터 추가
- 라벨 단위가 섞여 있고 빠진 잡초가 있어 mAP 가 실제 성능보다 낮게 나옵니다 → 라벨 기준 통일 후 재학습
- 실시간 웹 GUI 시연은 별도로 개발 중

## 실행 환경

- Windows 11, RTX 3090, Python 3.11
- PyTorch 2.11 (CUDA 12.8), Ultralytics 8.4.215

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 사용법

### 최종 모델로 바로 추론
최종 가중치: `runs/compare/main/yolov8s/weights/best.pt` (21.5MB)

```python
from ultralytics import YOLO
model = YOLO("runs/compare/main/yolov8s/weights/best.pt")
r = model.predict("image.png", imgsz=640, conf=0.25)[0]   # 잡초를 더 많이 찾으려면 conf=0.10
r.show()
```

### 처음부터 재현
데이터 경로는 기본값이 `D:/dataset/CornWeed/` 입니다. 다른 곳에 두면 각 스크립트의 `--src/--dst` 인자나 상단의 경로 변수, `data/cornweed.yaml` 의 `path` 를 바꿔 주세요.

```bash
python scripts/prepare_cornweed.py --src <압축 푼 maize_dataset 폴더> --dst <출력 폴더>   # train/val/test 분할
python scripts/train_compare.py          # 세 모델 학습 + test 평가 (100 epoch)
python scripts/benchmark_speed.py        # 추론 속도
python scripts/video_infer.py --help     # 영상 추론
python scripts/analyze_weed_errors.py    # 잡초 오류 원인 분석
```

## 폴더 구조

```
data/cornweed.yaml          데이터 설정 (prepare_cornweed.py 가 생성)
scripts/                    학습·평가·분석·그림 스크립트
runs/compare/main/          세 모델 학습 결과 (results.csv, 그래프, YOLOv8s best.pt)
runs/compare/img960, img1280   입력 해상도 실험
runs/aug/                   증강 강화 추가 학습 실험
results/                    분석 결과 표·그림
```

| 내용 | 스크립트 | 결과 |
|---|---|---|
| 모델 비교 (정확도·속도) | `train_compare.py`, `benchmark_speed.py` | `results/test_metrics_table.png`, `speed_table.png` |
| 실제 영상 확인 | `make_video.py`, `video_infer.py`, `analyze_misses.py` | `results/video/`, `results/misses/` (영상 파일 제외) |
| mAP 와 찾은 비율 | `analyze_weed_errors.py`, `plot_map_vs_discovery.py` | `results/weed_errors/`, `map_vs_discovery.png` |
| 오탐·위치 어긋남 확인 | `make_fp_gallery.py`, `make_error_examples.py` | `results/fp_check_100/`, `results/loc_check/` |
| learning curve, 과적합 | `plot_learning_curve.py`, `eval_train_test.py` | `results/learning_curve/`, `train_val_test_table.png` |
| 해상도·필터 실험 | `eval_weed_recall.py`, `visualize_imgsz.py`, `eval_containment_filter.py` | `runs/compare/img*/`, `results/label_check/` |

## 팀원

| 이름 | 역할 | 맡은 일 |
|---|---|---|
| 조승제 (팀장) | 프로젝트 총괄 및 모델 개발 | 프로젝트 방향 설정, 모델 전이학습 및 최적화, 비교 실험, 전체 시스템 통합 |
| 이창하 | 성능 평가 및 발표 | 모델별 성능 평가 및 비교, 실험 결과 분석, 발표 시나리오 구성 및 발표 |
| 김준표 | 실험 결과 시각화 및 발표 자료 제작 | 성능 평가 그래프 및 비교표 제작, 실험 결과 정리, PPT 제작 |
| 신진하 | 웹 UI 개발 | 웹 인터페이스 설계 및 구현, 실시간 탐지 결과 시각화, 사용자 조작 기능 구현 |
| 황유진 | 데이터셋 분석 및 전처리 | 데이터셋 조사, 라벨링 형식 분석, 데이터 분할 및 전처리, 데이터 특성 분석 |

## 라이선스
- 데이터셋: CornWeed, CC BY 4.0 (원 저작자 표기 필요)
- 모델·학습 코드: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
