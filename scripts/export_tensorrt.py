#!/usr/bin/env python
"""best.pt → TensorRT 엔진 변환. 반드시 배포할 Jetson 위에서 실행하세요.

TensorRT 엔진은 GPU 아키텍처와 TensorRT 버전에 묶여 있어서
Colab(T4)에서 만든 엔진은 Jetson Orin Nano에서 돌지 않습니다.

예시:
    python scripts/export_tensorrt.py --weights weights/best.pt              # FP16
    python scripts/export_tensorrt.py --weights weights/best.pt --int8 --data configs/data.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from droppings.config import setup_logging  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8 → TensorRT 엔진 변환")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--imgsz", type=int, default=1280, help="학습 해상도와 같게")
    p.add_argument("--int8", action="store_true", help="INT8 양자화 (캘리브레이션용 --data 필요)")
    p.add_argument("--data", type=Path, default=None, help="INT8 캘리브레이션용 data.yaml")
    p.add_argument("--workspace", type=float, default=2.0, help="TensorRT 작업 메모리(GB). 8GB 공유 메모리 고려")
    p.add_argument("--device", default="0")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    log = setup_logging()
    if not args.weights.is_file():
        log.error("가중치 파일이 없습니다: %s", args.weights)
        return 1
    if args.int8 and args.data is None:
        log.error("INT8 변환에는 --data(캘리브레이션 데이터)가 필요합니다")
        return 1

    from ultralytics import YOLO

    precision = "INT8" if args.int8 else "FP16"
    log.info("변환 시작: %s → TensorRT %s (imgsz=%d)", args.weights, precision, args.imgsz)
    engine_path = YOLO(str(args.weights)).export(
        format="engine",
        imgsz=args.imgsz,
        half=not args.int8,
        int8=args.int8,
        data=str(args.data) if args.data else None,
        workspace=args.workspace,
        device=args.device,
    )
    log.info("완료: %s", engine_path)
    log.info("다음 단계: python scripts/inference.py --weights %s --source <경로>", engine_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
