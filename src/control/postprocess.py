from dataclasses import dataclass
from typing import Tuple


@dataclass
class PostprocessConfig:
    max_magnitude: float = 8.0
    deadzone: float = 0.1
    ema_alpha: float = 0.2
    scale: float = 1.0


class ActionPostprocess:
    def __init__(self, config: PostprocessConfig) -> None:
        self.config = config
        self._ema_dx = 0.0
        self._ema_dy = 0.0

    def reset(self) -> None:
        self._ema_dx = 0.0
        self._ema_dy = 0.0

    def process(self, dx: float, dy: float) -> Tuple[float, float, bool]:
        cfg = self.config
        dx *= cfg.scale
        dy *= cfg.scale

        if abs(dx) < cfg.deadzone:
            dx = 0.0
        if abs(dy) < cfg.deadzone:
            dy = 0.0

        self._ema_dx = cfg.ema_alpha * dx + (1 - cfg.ema_alpha) * self._ema_dx
        self._ema_dy = cfg.ema_alpha * dy + (1 - cfg.ema_alpha) * self._ema_dy

        dx = self._ema_dx
        dy = self._ema_dy

        clipped = False
        if abs(dx) > cfg.max_magnitude:
            dx = max(-cfg.max_magnitude, min(cfg.max_magnitude, dx))
            clipped = True
        if abs(dy) > cfg.max_magnitude:
            dy = max(-cfg.max_magnitude, min(cfg.max_magnitude, dy))
            clipped = True

        return dx, dy, clipped
