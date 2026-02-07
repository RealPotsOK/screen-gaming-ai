from dataclasses import dataclass


@dataclass
class DatasetConfig:
    train_hz: int = 10
    frame_stack: int = 4
    movement_mode: str = "discrete_9"


DEFAULT_DATASET_CONFIG = DatasetConfig()
