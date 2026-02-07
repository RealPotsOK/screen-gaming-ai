import json
from pathlib import Path
from typing import Iterable, List


def write_manifest(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def split_episodes(episode_ids: List[int], train_ratio: float = 0.8, val_ratio: float = 0.1):
    total = len(episode_ids)
    if total == 0:
        return ([], [], [])
    if total == 1:
        return (episode_ids, [], [])
    if total == 2:
        return (episode_ids[:1], episode_ids[1:], [])

    train_end = max(1, int(total * train_ratio))
    val_end = max(train_end + 1, train_end + int(total * val_ratio))
    val_end = min(val_end, total - 1)
    return (
        episode_ids[:train_end],
        episode_ids[train_end:val_end],
        episode_ids[val_end:],
    )
