#!/usr/bin/env python
"""YOLOv8n 설치류 배설물 탐지 모델 학습.

예시:
    python scripts/train.py --config configs/train_v2.yaml
    python scripts/train.py --config configs/train_v2.yaml --set epochs=50 batch=4
    python scripts/train.py --resume runs/train/v2_imgsz1280_box8.5/weights/last.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from droppings.config import apply_overrides, load_config, save_config, setup_logging  # noqa: E402

METRIC_KEYS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "mAP50": "metrics/mAP50(B)",
    "mAP50-95": "metrics/mAP50-95(B)",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="설치류 배설물 탐지 YOLOv8 학습")
    p.add_argument("--config", type=Path, default=ROOT / "configs/train_v2.yaml", help="학습 설정 YAML")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="설정 덮어쓰기 (예: epochs=50)")
    p.add_argument("--resume", type=Path, default=None, help="이어서 학습할 last.pt 경로")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main() -> int:
    args = parse_args()
    log = setup_logging(args.log_level)

    from ultralytics import YOLO  # 무거운 import는 인자 검증 뒤로

    if args.resume is not None:
        if not args.resume.is_file():
            log.error("체크포인트가 없습니다: %s", args.resume)
            return 1
        log.info("학습 재개: %s", args.resume)
        YOLO(str(args.resume)).train(resume=True)
        return 0

    cfg = apply_overrides(load_config(args.config), args.set)
    exp, train_cfg = cfg["experiment"], cfg["train"]

    data_yaml = Path(cfg["data"]["yaml"])
    if not data_yaml.is_absolute():
        data_yaml = ROOT / data_yaml
    if not data_yaml.is_file():
        log.error("data.yaml이 없습니다: %s (Roboflow에서 내보낸 파일 경로를 확인하세요)", data_yaml)
        return 1

    log.info("실험: %s | 가중치: %s | 데이터: %s", exp["name"], cfg["model"]["weights"], data_yaml)
    log.info("학습 설정: %s", json.dumps(train_cfg, ensure_ascii=False))

    model = YOLO(cfg["model"]["weights"])
    start = time.perf_counter()
    metrics = model.train(
        data=str(data_yaml),
        project=str(ROOT / exp["project"]),
        name=exp["name"],
        seed=exp.get("seed", 0),
        exist_ok=False,
        **train_cfg,
    )
    elapsed_h = (time.perf_counter() - start) / 3600

    save_dir = Path(model.trainer.save_dir)
    save_config(cfg, save_dir / "resolved_config.yaml")

    summary = {"experiment": exp["name"], "hours": round(elapsed_h, 3)}
    if metrics is not None:
        results = metrics.results_dict
        summary.update({k: round(float(results[v]), 4) for k, v in METRIC_KEYS.items() if v in results})
        summary["inference_ms_per_image"] = round(float(metrics.speed.get("inference", float("nan"))), 2)
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info("완료 (%.3fh) → %s", elapsed_h, save_dir)
    log.info("검증 결과: %s", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
