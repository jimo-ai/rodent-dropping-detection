#!/usr/bin/env python
"""Roboflow에서 rat_droppings2 데이터셋을 YOLOv8 포맷으로 내려받는다.

API 키는 코드에 쓰지 않고 환경 변수 ROBOFLOW_API_KEY(또는 .env)로 받는다.

예시:
    export ROBOFLOW_API_KEY=<your-key>
    python scripts/download_dataset.py --version 3
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from droppings.config import setup_logging  # noqa: E402


def load_dotenv(path: Path) -> None:
    """의존성 없이 .env의 KEY=VALUE 줄을 환경 변수로 읽는다."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Roboflow 데이터셋 다운로드")
    p.add_argument("--workspace", default="-tly8s")
    p.add_argument("--project", default="rat_droppings2")
    p.add_argument("--version", type=int, default=3)
    p.add_argument("--format", default="yolov8")
    p.add_argument("--out", type=Path, default=ROOT / "datasets")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    log = setup_logging()
    load_dotenv(ROOT / ".env")

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        log.error("ROBOFLOW_API_KEY가 없습니다. 환경 변수나 .env 파일에 넣어 주세요.")
        return 1

    from roboflow import Roboflow

    target = args.out / f"{args.project}-{args.version}"
    args.out.mkdir(parents=True, exist_ok=True)
    log.info("다운로드: %s/%s v%d → %s", args.workspace, args.project, args.version, target)
    project = Roboflow(api_key=api_key).workspace(args.workspace).project(args.project)
    dataset = project.version(args.version).download(args.format, location=str(target))
    log.info("완료: %s/data.yaml", dataset.location)
    return 0


if __name__ == "__main__":
    sys.exit(main())
