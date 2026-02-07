from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple, Optional

from dataset_builder.action_schema import ActionSchema


@dataclass
class InputEvent:
    t_ms: int
    keys: Dict[str, bool]
    mouse: Dict[str, object] | None = None


def parse_inputs(lines: Iterable[str]) -> List[InputEvent]:
    import json

    events: List[InputEvent] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        payload = json.loads(line)
        t_ms = int(payload["t_ms"])
        keys = payload.get("keys") or {}
        mouse = payload.get("mouse")
        events.append(InputEvent(t_ms=t_ms, keys=dict(keys), mouse=mouse))
    events.sort(key=lambda e: e.t_ms)
    return events


def movement_label(keys: Dict[str, bool]) -> str:
    up = bool(keys.get("up"))
    down = bool(keys.get("down"))
    left = bool(keys.get("left"))
    right = bool(keys.get("right"))

    if up and left:
        return "up_left"
    if up and right:
        return "up_right"
    if down and left:
        return "down_left"
    if down and right:
        return "down_right"
    if up:
        return "up"
    if down:
        return "down"
    if left:
        return "left"
    if right:
        return "right"
    return "idle"


def hold_last_value(events: List[InputEvent], t_ms: int, default_keys: Dict[str, bool]) -> Dict[str, bool]:
    current = dict(default_keys)
    for event in events:
        if event.t_ms > t_ms:
            break
        current.update(event.keys)
    return current


def encode_action(schema: ActionSchema, keys: Dict[str, bool]) -> Tuple[int, List[int]]:
    label = movement_label(keys)
    move_idx = schema.movement_labels.index(label)
    buttons = [1 if keys.get(name) else 0 for name in schema.button_names]
    return move_idx, buttons


def sample_times_ms(duration_ms: int, train_hz: int) -> List[int]:
    step = int(1000 / train_hz)
    return list(range(0, duration_ms + 1, step))


def _mouse_to_dxdy(mouse: Optional[Dict[str, object]], last_pos: Optional[Tuple[float, float]]) -> Tuple[float, float, Optional[Tuple[float, float]]]:
    if not mouse:
        return 0.0, 0.0, last_pos
    if "dx" in mouse and "dy" in mouse:
        return float(mouse.get("dx", 0.0)), float(mouse.get("dy", 0.0)), last_pos
    if "x" in mouse and "y" in mouse:
        x = float(mouse.get("x", 0.0))
        y = float(mouse.get("y", 0.0))
        if last_pos is None:
            return 0.0, 0.0, (x, y)
        return x - last_pos[0], y - last_pos[1], (x, y)
    return 0.0, 0.0, last_pos


def align_events(
    events: List[InputEvent],
    schema: ActionSchema,
    train_hz: int,
    duration_ms: int,
) -> List[Tuple[int, int, List[int], float, float]]:
    samples: List[Tuple[int, int, List[int], float, float]] = []
    default_keys = {name: False for name in schema.keymap.keys()}
    idx = 0
    current_keys = dict(default_keys)
    current_mouse: Optional[Dict[str, object]] = None
    last_pos: Optional[Tuple[float, float]] = None

    for t_ms in sample_times_ms(duration_ms, train_hz):
        while idx < len(events) and events[idx].t_ms <= t_ms:
            current_keys.update(events[idx].keys)
            if events[idx].mouse is not None:
                current_mouse = dict(events[idx].mouse)
            idx += 1
        move_idx, buttons = encode_action(schema, current_keys)
        dx, dy, last_pos = _mouse_to_dxdy(current_mouse, last_pos)
        samples.append((t_ms, move_idx, buttons, dx, dy))
    return samples
