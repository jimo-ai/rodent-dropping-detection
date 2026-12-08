"""배포 단계 후처리: 종횡비 필터와 연속 프레임 트리거.

Ultralytics에 의존하지 않도록 numpy 배열만 다룬다. 그래서 단위 테스트와
ROS 2 노드에서 그대로 재사용할 수 있다.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


def aspect_ratio_mask(xywh: np.ndarray, min_ratio: float = 1.4) -> np.ndarray:
    """긴 변 / 짧은 변 >= min_ratio 인 박스만 True.

    원형에 가까운 돌멩이(비율 ~1.0)를 걸러 내고 타원형 배설물만 남긴다.

    한계: 축 정렬 박스라서 45도로 기울어진 타원은 비율이 1에 가까워져
    걸러질 수 있다. 회전 박스(OBB) 모델이 근본 대안이다.

    Args:
        xywh: (N, 4) 배열, 각 행은 (cx, cy, w, h).
        min_ratio: 남길 최소 종횡비.

    Returns:
        (N,) bool 배열.
    """
    xywh = np.asarray(xywh, dtype=float).reshape(-1, 4)
    w, h = xywh[:, 2], xywh[:, 3]
    long_side = np.maximum(w, h)
    short_side = np.minimum(w, h)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(short_side > 0, long_side / short_side, 0.0)
    return ratio >= min_ratio


@dataclass
class TemporalTrigger:
    """최근 `window` 프레임 중 `min_hits` 프레임 이상 검출되면 트리거.

    한 프레임에만 튀는 오탐으로 소독액을 분사하지 않게 한다.
    로봇이 움직이므로 같은 위치인지는 보지 않는다. 위치 단위로 누적하려면
    Depth로 구한 지면 좌표를 격자로 나눠 격자별로 이 객체를 하나씩 둔다.
    """

    window: int = 5
    min_hits: int = 3
    _history: deque = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not 1 <= self.min_hits <= self.window:
            raise ValueError("1 <= min_hits <= window 이어야 합니다")
        self._history = deque(maxlen=self.window)

    def update(self, num_detections: int) -> bool:
        """현재 프레임의 검출 개수를 넣고, 트리거 여부를 돌려준다."""
        self._history.append(num_detections > 0)
        return sum(self._history) >= self.min_hits

    def reset(self) -> None:
        self._history.clear()
