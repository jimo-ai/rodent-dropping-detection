import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from droppings.config import apply_overrides  # noqa: E402
from droppings.postprocess import TemporalTrigger, aspect_ratio_mask  # noqa: E402


def test_aspect_ratio_keeps_elongated_boxes():
    boxes = np.array([
        [10, 10, 10, 10],   # 원형 돌멩이: 1.0 → 제거
        [10, 10, 14, 10],   # 1.4 → 유지 (경계값)
        [10, 10, 6, 15],    # 세로로 긴 배설물: 2.5 → 유지
        [10, 10, 0, 5],     # 퇴화 박스 → 제거
    ])
    assert aspect_ratio_mask(boxes, 1.4).tolist() == [False, True, True, False]


def test_aspect_ratio_empty_input():
    assert aspect_ratio_mask(np.empty((0, 4))).shape == (0,)


def test_temporal_trigger_ignores_single_frame_spike():
    t = TemporalTrigger(window=5, min_hits=3)
    assert [t.update(n) for n in [0, 2, 0, 0, 0]] == [False] * 5


def test_temporal_trigger_fires_on_consistent_detections():
    t = TemporalTrigger(window=5, min_hits=3)
    assert [t.update(n) for n in [1, 0, 1, 1]] == [False, False, False, True]


def test_temporal_trigger_rejects_bad_params():
    with pytest.raises(ValueError):
        TemporalTrigger(window=3, min_hits=4)


def test_overrides_resolve_section_and_types():
    cfg = {"train": {"epochs": 120, "cos_lr": True}, "experiment": {"name": "a"}}
    out = apply_overrides(cfg, ["epochs=50", "cos_lr=false", "experiment.name=b"])
    assert out["train"] == {"epochs": 50, "cos_lr": False}
    assert out["experiment"]["name"] == "b"
    assert cfg["train"]["epochs"] == 120  # 원본은 그대로
