#!/usr/bin/env python
"""학습된 모델로 배설물 탐지 + 후처리(종횡비 필터, 연속 프레임 트리거).

예시:
    python scripts/inference.py --source samples/
    python scripts/inference.py --source field.mp4 --set conf=0.55 postprocess.temporal.enabled=true
    python scripts/inference.py --weights weights/best.engine --source 0    # 카메라, TensorRT 엔진
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from droppings.config import apply_overrides, load_config, save_config, setup_logging  # noqa: E402
from droppings.postprocess import TemporalTrigger, aspect_ratio_mask  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="설치류 배설물 탐지 추론")
    p.add_argument("--config", type=Path, default=ROOT / "configs/infer.yaml", help="추론 설정 YAML")
    p.add_argument("--source", required=True, help="이미지/폴더/비디오 경로 또는 카메라 번호")
    p.add_argument("--weights", default=None, help="설정의 model.weights 덮어쓰기 (.pt 또는 .engine)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="설정 덮어쓰기 (예: conf=0.55)")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main() -> int:
    args = parse_args()
    log = setup_logging(args.log_level)

    cfg = apply_overrides(load_config(args.config), args.set)
    weights = args.weights or cfg["model"]["weights"]
    if not Path(weights).is_file():
        log.error("가중치 파일이 없습니다: %s", weights)
        return 1

    import cv2
    from ultralytics import YOLO

    pp, vis, out = cfg["postprocess"], cfg["visualize"], cfg["output"]
    out_dir = Path(out["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "resolved_config.yaml")

    trigger = None
    if pp["temporal"]["enabled"]:
        trigger = TemporalTrigger(pp["temporal"]["window"], pp["temporal"]["min_hits"])

    model = YOLO(weights, task="detect")
    log.info("가중치: %s | 소스: %s | conf=%.2f iou=%.2f",
             weights, args.source, cfg["predict"]["conf"], cfg["predict"]["iou"])

    source = int(args.source) if args.source.isdigit() else args.source
    records, n_raw, n_kept, infer_ms = [], 0, 0, []

    for i, r in enumerate(model.predict(source=source, stream=True, verbose=False, **cfg["predict"])):
        xywh = r.boxes.xywh.cpu().numpy()
        n_raw += len(xywh)

        if pp["aspect_ratio"]["enabled"] and len(xywh):
            keep = aspect_ratio_mask(xywh, pp["aspect_ratio"]["min_ratio"]).nonzero()[0].tolist()
            r = r[keep]
        n_kept += len(r.boxes)
        infer_ms.append(r.speed.get("inference", 0.0))

        fired = trigger.update(len(r.boxes)) if trigger else None
        if fired:
            log.info("[frame %d] 분사 트리거 (검출 %d개)", i, len(r.boxes))

        name = Path(r.path).stem if r.path else f"frame_{i:06d}"
        if vis["save"]:
            img = r.plot(labels=vis["labels"], conf=vis["conf"], line_width=vis["line_width"])
            cv2.imwrite(str(out_dir / f"{name}_{i:06d}.jpg"), img)

        if out["save_json"]:
            records.append({
                "frame": i,
                "source": r.path,
                "trigger": fired,
                "detections": [
                    {"xyxy": [round(v, 1) for v in box], "conf": round(c, 4), "cls": int(k)}
                    for box, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())
                ],
            })

    if out["save_json"]:
        (out_dir / "detections.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    n_frames = len(infer_ms)
    mean_ms = sum(infer_ms) / n_frames if n_frames else 0.0
    log.info("프레임 %d개 | 검출 %d → 후처리 후 %d | 평균 추론 %.1fms", n_frames, n_raw, n_kept, mean_ms)
    log.info("결과 저장: %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
