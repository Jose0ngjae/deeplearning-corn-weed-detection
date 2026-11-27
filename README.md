# CornWeed 잡초·옥수수 탐지 (YOLOv8s)

농업 로봇이 위에서 내려다보며 찍은 옥수수밭 이미지에서 **잡초(weeds)와 옥수수(maize)를 찾는** 객체 탐지 모델입니다.
YOLOv8s / YOLO11s / YOLO26s 세 모델을 같은 조건으로 전이학습해 비교했고, 정확도는 비슷하면서 가장 빠른 **YOLOv8s (입력 640)** 를 최종 모델로 골랐습니다.

> 딥러닝 캡스톤 과제 (2026)

## 결과 요약

| 항목 | 값 (테스트셋 712장) |
|---|---|
| 전체 mAP50 / mAP50-95 | 0.849 / 0.525 |
| 잡초 AP50 / 옥수수 AP50 | 0.753 / 0.945 |
| **잡초 위치를 찾은 비율** | **91.5%** (conf 0.25), **97.0%** (conf 0.10) |
| 추론 속도 (RTX 3090, 전처리+추론+후처리) | 약 8 ms / 장 (약 120~135 FPS) |

- 잡초는 mAP 보다 실제로 더 잘 찾습니다. mAP 가 낮은 주된 이유는 **라벨 단위가 섞여 있음**(덩어리 하나로 친 라벨과 포기마다 친 라벨)과 **잡초가 작음**(중앙값 21px) 입니다. → [분석](#4-잡초-map-가-낮은-이유)
- 학습에 없던 날짜(2021-08-02)의 영상에서는 과다 노출·색 틀어짐 장면에서 탐지가 끊깁니다. → [한계](#한계와-향후-과제)

![mAP 와 찾은 비율](results/map_vs_discovery.png)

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
python scripts/eval_train_test.py        # train/val/test 성능 비교 (과적합 확인)
python scripts/plot_learning_curve.py    # learning curve
```

## 폴더 구조

```
data/cornweed.yaml          데이터 설정 (prepare_cornweed.py 가 생성)
scripts/                    학습·평가·분석·그림 스크립트
runs/compare/main/          세 모델 학습 결과 (results.csv, 그래프, YOLOv8s best.pt)
runs/compare/img960, img1280   입력 해상도 실험
runs/aug/                   증강 강화 추가 학습 실험
results/                    분석 결과 표·그림 (아래 표 참고)
```

## 실험과 분석

| # | 내용 | 스크립트 | 결과 |
|---|---|---|---|
| 1 | 세 모델 비교 (정확도·속도) | `train_compare.py`, `benchmark_speed.py` | `results/test_metrics_table.png`, `speed_table.png` |
| 2 | learning curve, epoch 설정 | `plot_learning_curve.py` | `results/learning_curve/` |
| 3 | train/val/test 성능 (과적합 확인) | `eval_train_test.py` | `results/train_val_test_table.png` |
| 4 | 잡초 mAP 가 낮은 이유 | `analyze_weed_errors.py`, `plot_map_vs_discovery.py` | `results/weed_errors/`, `map_vs_discovery.png` |
| 5 | 놓치는 잡초·옥수수의 특징 | `analyze_misses.py` | `results/misses/` |
| 6 | 오탐·위치 어긋남 박스 직접 확인 | `make_fp_gallery.py`, `make_error_examples.py` | `results/fp_check_100/`, `results/loc_check/`, `results/weed_errors/examples_*.jpg` |
| 7 | 입력 해상도 640 / 960 / 1280 | `train_compare.py`, `eval_weed_recall.py`, `visualize_imgsz.py` | `runs/compare/img*/`, `results/sample/` |
| 8 | 겹친 박스 후처리 필터 | `eval_containment_filter.py` | `results/label_check/` |
| 9 | 처음 보는 날짜 영상 (08-02) | `make_video.py`, `video_infer.py` | `results/video/` (영상 파일 제외) |

### 1. 모델 비교 (테스트셋)

| 모델 | Precision | Recall | mAP50 | mAP50-95 | AP50 잡초 | AP50 옥수수 | 속도 |
|---|---|---|---|---|---|---|---|
| **YOLOv8s** | 0.841 | 0.813 | **0.849** | 0.525 | **0.753** | 0.945 | **약 8.0 ms** |
| YOLO11s | 0.834 | 0.814 | 0.844 | 0.527 | 0.741 | 0.946 | 약 9.2 ms |
| YOLO26s | 0.840 | 0.812 | 0.844 | 0.527 | 0.736 | 0.952 | 약 9.7 ms |

정확도 차이는 mAP50 기준 0.5%p 이내로 거의 같고, 세 번 측정 모두 YOLOv8s 가 가장 빨라 최종 모델로 선택했습니다.

### 2~3. 학습과 과적합 방지
- COCO 사전학습 가중치에서 전체 미세조정, AdamW, lr0 0.001, 100 epoch, batch 16, seed 0
- 과적합 방지: 사전학습 가중치, mosaic 등 증강 (마지막 10 epoch 는 mosaic 끔), weight decay 0.0005, **val mAP50-95 최고 epoch 의 best.pt 사용**
- YOLOv8s 는 62 epoch 에서 val 최고점, 이후 val loss 는 평평하거나 약간 증가
- train / val / test mAP50 = 0.929 / 0.898 / 0.849

### 4. 잡초 mAP 가 낮은 이유
틀린 잡초 예측(conf ≥ 0.25)을 원인별로 나누고, 그 종류만 없앴을 때 AP50 이 얼마나 오르는지 계산했습니다.

| 틀린 예측 종류 | 비율 | 없애면 AP50 |
|---|---|---|
| 라벨 단위 차이 (덩어리 ↔ 포기) | 53% | +0.071 |
| 배경 오탐 | 26% | +0.026 |
| 위치 어긋남 (IoU 0.1~0.5) | 14% | +0.016 |
| 같은 잡초에 박스 중복 | 7% | +0.006 |

- 같은 잡초에 박스를 여러 개 치는 것(과다 감지)은 mAP 를 거의 깎지 않습니다.
- 정답 잡초 중 77.6% 는 박스까지 맞췄고, 13.9% 는 자리는 찾았지만 박스 단위가 달랐고, 8.5% 는 놓쳤습니다.
- "배경 오탐" 100개를 직접 보니 **52개는 라벨에 빠진 실제 잡초**, 41개는 애매, 7개만 확실한 오탐이었습니다 (`results/fp_check_100/index.csv`).

각 예시는 왼쪽이 정답 라벨(파랑 잡초, 초록 옥수수, 흰 점선 = 예측 박스 자리), 오른쪽이 모델 예측(빨강 = 해당 박스)입니다.

**배경 오탐 예시** — 위 두 줄은 정답 라벨에 빠진 실제 잡초를 모델이 찾은 경우, 아래 줄은 옥수수 잎을 잡초로 잘못 잡은 확실한 오탐입니다.

![배경 오탐 예시](results/weed_errors/examples_fp.jpg)

**위치 어긋남 예시** — 같은 잡초를 찾았지만, 박스가 정답보다 크거나 작아서 IoU 가 0.5 를 넘지 못해 오답 처리된 경우입니다. 잡초가 작아서 몇 픽셀 차이로도 기준을 넘지 못합니다.

![위치 어긋남 예시](results/weed_errors/examples_loc.jpg)

### 5. 놓치는 경우
- 10px 미만의 아주 작은 잡초 싹은 32% 를 놓침 (20px 이상은 약 5%)
- 80px 미만의 어린 옥수수는 10.5% 를 놓침 (150px 이상은 0%)

### 7~8. 시도했지만 채택하지 않은 것
- **입력 해상도 960 / 1280**: 테스트 mAP50 이 0.849 (640) / 0.844 (960) / 0.847 (1280) 로 개선이 없고 속도만 느려져 640 유지 (놓치는 원인이 해상도보다 라벨 단위와 촬영 조건이기 때문)
- **겹친 박스 제거 필터**: mAP 가 떨어지고 찾은 비율은 그대로여서 적용하지 않음
- **증강 강화 추가 학습**: 원본 모델보다 낫지 않아 원본 유지

## 한계와 향후 과제
- 학습 데이터가 2021년 7월의 이틀치뿐이라, 다른 날짜(08-02 영상)의 과다 노출·색 틀어짐 장면에서는 1,510프레임 중 144프레임에서 탐지가 0이 됩니다.
- 라벨 단위가 섞여 있고 빠진 잡초가 있어 mAP 가 실제 성능보다 낮게 나옵니다 → 라벨 기준 통일 후 재학습
- 독일 한 밭의 데이터만 사용 → 다른 지역·날짜·조명 데이터 추가
- 실시간 웹 GUI 시연은 별도로 개발 중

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
