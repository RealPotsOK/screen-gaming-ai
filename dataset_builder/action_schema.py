import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


DEFAULT_KEYMAP = {
    "up": ["w", "up"],
    "down": ["s", "down"],
    "left": ["a", "left"],
    "right": ["d", "right"],
    "interact": ["e", "space"],
    "map": ["tab"],
}


MOVEMENT_LABELS = [
    "idle",
    "up",
    "down",
    "left",
    "right",
    "up_left",
    "up_right",
    "down_left",
    "down_right",
]


@dataclass
class ActionSchema:
    movement_mode: str
    movement_labels: List[str]
    button_names: List[str]
    keymap: Dict[str, List[str]]


def default_schema() -> ActionSchema:
    return ActionSchema(
        movement_mode="discrete_9",
        movement_labels=list(MOVEMENT_LABELS),
        button_names=["interact", "map"],
        keymap=dict(DEFAULT_KEYMAP),
    )


def load_or_create_schema(path: Path) -> ActionSchema:
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        return ActionSchema(
            movement_mode=raw["movement_mode"],
            movement_labels=list(raw["movement_labels"]),
            button_names=list(raw["button_names"]),
            keymap={k: list(v) for k, v in raw["keymap"].items()},
        )

    schema = default_schema()
    payload = {
        "movement_mode": schema.movement_mode,
        "movement_labels": schema.movement_labels,
        "button_names": schema.button_names,
        "keymap": schema.keymap,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return schema
