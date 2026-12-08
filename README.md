# Rodent Dropping Detection for Poultry-Farm Disinfection Robot

양계장 외곽을 자율주행하는 방역 로봇에서 쥐 배설물(5~10mm)을 탐지하는 YOLOv8n 비전 파이프라인입니다.

기업 연계 산학협력 캡스톤 프로젝트 · 2026

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8n-111F68)
![Roboflow](https://img.shields.io/badge/Dataset-Roboflow-6706CE)
![Jetson](https://img.shields.io/badge/NVIDIA-Jetson%20Orin%20Nano%208GB-76B900?logo=nvidia&logoColor=white)

| 항목 | 내용 |
| --- | --- |
| 목표 | 100m급 양계장 외곽 비포장·경사 노면을 자율주행하며 설치류 흔적을 찾고 소독액을 국소 분사 |
| 탐지 대상 | 쥐 실물 대신 배설물 (로봇 소음으로 쥐가 먼저 도피해 실물 조우가 드묾) |
| 모델 | YOLOv8n, COCO 사전학습 가중치 기반 전이학습 (fused: 73 layers, 3.13M params, 8.6 GFLOPs) |
| 데이터 | Roboflow 커스텀 데이터셋 `rat_droppings2` v1 → v3 |
| 결과 (v2) | mAP@50 0.522 · Precision 0.564 · Recall 0.487 (Tesla T4) |
| 결과 (v3) | mAP@50 0.483 · Precision 0.527 · Recall 0.497 (Tesla T4) |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sensors["센서"]
        LIDAR["2D LiDAR"]
        RGB["RGB 카메라"]
        DEPTH["하향 Depth 카메라"]
    end

    subgraph Jetson["Jetson Orin Nano 8GB · ROS 2"]
        SLAM["SLAM / Nav2<br/>자율주행"]
        DET["YOLOv8n<br/>배설물 탐지"]
        POST["후처리<br/>종횡비 필터 · 연속 프레임 트리거"]
        LOC["3D 좌표 변환<br/>Depth 정합"]
    end

    subgraph Actuators["구동부"]
        MCU["STM32 제어보드<br/>엔코더 모터"]
        SPRAY["소독액 국소 분사"]
    end

    LIDAR --> SLAM
    RGB --> DET --> POST --> LOC
    DEPTH --> LOC
    DEPTH -->|바닥 장애물| SLAM
    SLAM -->|cmd_vel| MCU
    LOC -->|분사 좌표| SPRAY
```

### 하드웨어 선정 (예산 약 150만 원)

| 항목 | 제외한 선택지 | 제외 이유 | 선택 |
| --- | --- | --- | --- |
| Edge AI | Jetson Nano(구형), 4GB 모델 | CPU·GPU 통합 메모리에서 ROS 2 + YOLO 동시 구동 시 OOM | Jetson Orin Nano 8GB |
| 주행 플랫폼 | 메카넘 휠, 엔코더 없는 RC 베이스 | 실외 이물질 끼임, 오도메트리 불가 | STM32 오픈소스 보드 + 엔코더 모터 4WD/러버 트랙 (검토) |
| 센서 | Depth 카메라 3대 단독 | 야외 태양광 IR 간섭, 짧은 유효거리, 연산 과부하 | 2D LiDAR + 하향 Depth + RGB |

---

## Training

5~10mm 객체가 학습 과정에서 뭉개지지 않도록 해상도와 증강을 조정했습니다. 설정 파일: [`configs/train_v3.yaml`](configs/train_v3.yaml)

| 파라미터 | 값 (기본값) | 이유 |
| --- | --- | --- |
| `imgsz` | 1280 (640) | 640에서는 배설물이 몇 픽셀로 뭉개짐 |
| `batch` | 8 (16) | 1280 해상도에서 T4 메모리 한계 |
| `mosaic` | 0.5 (1.0) | 4장 축소 합성 시 초소형 객체가 노이즈화 |
| `mixup` | 0.0 | 반투명 합성이 작은 객체 경계를 흐림 |
| `scale` | 0.3 (0.5) | 과도한 축소 증강 방지 |
| `degrees` | 10.0 (0.0) | 배설물 방향이 제각각 |
| `optimizer` / `lr0` / `lrf` / `cos_lr` | AdamW / 0.001 / 0.01 / True | 소량 데이터 미세조정 수렴 안정화 |
| `box` | 8.5 (7.5) | 작은 박스는 몇 픽셀 오차로 IoU가 크게 떨어짐 |
| `epochs` / `patience` | 120 / 25 | Early Stopping |

---

## Troubleshooting

### 밀집 객체 라벨 가림

기본 시각화의 라벨 텍스트 박스가 배설물의 70% 이상을 덮어 결과를 눈으로 확인할 수 없었습니다. `plot(labels=False, conf=False, line_width=1)`로 바꾸고, NMS `iou=0.40`으로 겹친 중복 박스를 정리했습니다.

### 자갈 · 돌멩이 · 타이어 트레드 오탐

둥글고 어두운 자갈과 타이어 자국을 배설물로 탐지했습니다. 학습 데이터에 배설물 없는 자갈 바닥 이미지가 거의 없는 것이 원인이었습니다.

- 추론 `conf`를 0.50~0.55로 상향
- 배설물 없는 자갈·흙·콘크리트 배경(빈 라벨)을 Negative Sample로 추가해 데이터셋 v3 구성

### 후처리

[`src/droppings/postprocess.py`](src/droppings/postprocess.py)

- 종횡비 필터: 바운딩 박스 긴 변/짧은 변 ≥ 1.4만 유지 (원형 돌멩이 제외). 축 정렬 박스라 45°로 기울어진 배설물은 비율이 1에 가까워지는 한계가 있습니다.
- 연속 프레임 트리거: 최근 5프레임 중 3프레임 이상 검출될 때만 분사 신호

---

## Results

| 버전 | 데이터 | Precision | Recall | mAP@50 | mAP@50-95 | 학습 |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| v2 | 초소형 객체 튜닝 적용 | 0.564 | 0.487 | 0.522 | 0.254 | 77 epoch Early Stop (best 52), 0.205h |
| v3 | v2 + Negative Sample (train 264장) | 0.527 | 0.497 | 0.483 | 0.237 | 43 epoch Early Stop (best 18), 0.166h |

- 환경: Google Colab, Tesla T4
- 검증셋: v2·v3 동일, 15 images · 181 instances
- 추론 속도 (T4, PyTorch): v2 13.7ms/image, v3 16.1ms/image

검증셋 15장은 모두 배설물이 있는 이미지라, v3에서 추가한 Negative Sample의 효과(배경 오탐 감소)는 위 지표에 드러나지 않습니다. 검증셋 규모가 작아 버전 간 차이도 변동 범위 안일 수 있습니다.

---

## Usage

```bash
pip install -r requirements.txt
pip install -e .
```

### 데이터셋

Roboflow API 키는 환경 변수로 넘깁니다 ([`.env.example`](.env.example)).

```bash
export ROBOFLOW_API_KEY=<your-key>
python scripts/download_dataset.py --version 3
```

### 학습

```bash
python scripts/train.py --config configs/train_v3.yaml
python scripts/train.py --config configs/train_v3.yaml --set epochs=50 batch=4   # 설정 덮어쓰기
python scripts/train.py --resume runs/train/v3_1280_tuned/weights/last.pt         # 재개
```

결과 폴더에 `resolved_config.yaml`(최종 설정)과 `summary.json`(지표)이 저장됩니다.

### 추론

```bash
python scripts/inference.py --weights weights/best.pt --source samples/
python scripts/inference.py --weights weights/best.pt --source field.mp4 --set postprocess.temporal.enabled=true
```

출력: `runs/infer/`에 시각화 이미지와 `detections.json`

### TensorRT 변환

Jetson에서 실행해야 합니다. TensorRT 엔진은 GPU 아키텍처에 묶여 있어 Colab에서 만든 엔진은 Jetson에서 동작하지 않습니다.

```bash
python scripts/export_tensorrt.py --weights weights/best.pt --imgsz 1280
```

### Python

```python
from ultralytics import YOLO
from droppings.postprocess import aspect_ratio_mask

model = YOLO("weights/best.pt")
r = model.predict("samples/field_01.jpg", imgsz=1280, conf=0.50, iou=0.40)[0]

keep = aspect_ratio_mask(r.boxes.xywh.cpu().numpy(), min_ratio=1.4)
r = r[keep.nonzero()[0].tolist()]
r.save("result.jpg", labels=False, conf=False, line_width=1)
```

---

## Structure

```
rodent-dropping-detection/
├── configs/
│   ├── data.yaml
│   ├── train_v2.yaml
│   ├── train_v3.yaml
│   └── infer.yaml
├── notebooks/
│   └── mouse_v3.ipynb         # v3 학습 Colab 노트북
├── scripts/
│   ├── download_dataset.py
│   ├── train.py
│   ├── inference.py
│   └── export_tensorrt.py
├── src/droppings/
│   ├── config.py              # YAML 설정 · 로깅
│   └── postprocess.py         # 종횡비 필터 · 연속 프레임 트리거
└── tests/
    └── test_postprocess.py
```
