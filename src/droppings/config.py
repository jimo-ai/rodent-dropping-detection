"""YAML 설정 로드, CLI 덮어쓰기, 로깅 설정."""

from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """YAML 설정 파일을 dict로 읽는다."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {path}")
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"설정 파일 최상위는 mapping이어야 합니다: {path}")
    return cfg


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """`train.epochs=50` 형태의 문자열로 설정값을 덮어쓴다.

    점(.)이 없는 키는 학습/추론 섹션에서 찾는다: `epochs=50`은
    `train.epochs`가 있으면 그것을, 없으면 `predict.epochs`를 바꾼다.
    값은 YAML로 해석하므로 `true`, `0.5`, `[1, 2]` 모두 타입이 유지된다.
    """
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set 값은 key=value 형식이어야 합니다: {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        parts = key.strip().split(".")
        if len(parts) == 1:
            parts = [_default_section(cfg, parts[0]), parts[0]]
        node = cfg
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ValueError(f"{key}: 중간 키 {p!r}가 mapping이 아닙니다")
        node[parts[-1]] = value
    return cfg


def _default_section(cfg: dict[str, Any], key: str) -> str:
    for section in ("train", "predict"):
        if isinstance(cfg.get(section), dict) and key in cfg[section]:
            return section
    if "train" in cfg:
        return "train"
    return "predict"


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    """실험 재현을 위해 최종 설정(덮어쓰기 반영)을 저장한다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def setup_logging(level: str = "INFO", log_file: str | Path | None = None) -> logging.Logger:
    """콘솔(+선택적으로 파일)에 로그를 남기는 루트 로거를 만든다."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("droppings")
