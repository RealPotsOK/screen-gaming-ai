import json
import time
from typing import Dict, Optional


def make_hello(version: str, mode: str, max_rate_hz: int) -> Dict[str, object]:
    return {
        "type": "hello",
        "version": version,
        "mode": mode,
        "max_rate_hz": max_rate_hz,
        "ts": time.time(),
    }


def make_ping(seq: int) -> Dict[str, object]:
    return {
        "type": "ping",
        "seq": seq,
        "ts": time.time(),
    }


def make_move(
    seq: int,
    mode: str,
    dx: Optional[float] = None,
    dy: Optional[float] = None,
    x: Optional[float] = None,
    y: Optional[float] = None,
    dt_ms: Optional[float] = None,
    conf: Optional[float] = None,
    clip: Optional[bool] = None,
) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "type": "move",
        "mode": mode,
        "seq": seq,
        "ts": time.time(),
    }
    if mode == "rel":
        payload.update({"dx": dx or 0.0, "dy": dy or 0.0})
    else:
        payload.update({"x": x or 0.0, "y": y or 0.0})
    if dt_ms is not None:
        payload["dt_ms"] = dt_ms
    if conf is not None:
        payload["conf"] = conf
    if clip is not None:
        payload["clip"] = clip
    return payload


def encode_message(message: Dict[str, object]) -> bytes:
    return (json.dumps(message) + "\n").encode("utf-8")
