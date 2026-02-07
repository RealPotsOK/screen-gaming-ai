import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional


@dataclass
class EpisodePaths:
    episode_id: int
    id_str: str
    partial_dir: Path
    final_dir: Path
    video_part: Path
    meta_part: Path
    inputs_part: Path
    log_path: Path


class EpisodeStore:
    def __init__(self, dataset_root: Path) -> None:
        self.dataset_root = dataset_root
        self.episodes_dir = self.dataset_root / "episodes"
        self.tmp_dir = self.dataset_root / "_tmp"
        self.failures_dir = self.dataset_root / "ffmpeg_failures"
        self.index_file = self.dataset_root / "index.jsonl"
        self._next_id = self._scan_next_episode_id()

    def ensure_layout(self) -> None:
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.failures_dir.mkdir(parents=True, exist_ok=True)
        self.index_file.touch(exist_ok=True)

    def cleanup_partials(self) -> None:
        if not self.tmp_dir.exists():
            return
        for path in self.tmp_dir.glob("ep_*.partial"):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)

    def next_episode_id(self) -> int:
        episode_id = self._next_id
        self._next_id += 1
        return episode_id

    def paths_for(self, episode_id: int) -> EpisodePaths:
        id_str = f"{episode_id:06d}"
        partial_dir = self.tmp_dir / f"ep_{id_str}.partial"
        final_dir = self.episodes_dir / id_str
        return EpisodePaths(
            episode_id=episode_id,
            id_str=id_str,
            partial_dir=partial_dir,
            final_dir=final_dir,
            video_part=partial_dir / "video.mp4.part",
            meta_part=partial_dir / "meta.json.part",
            inputs_part=partial_dir / "inputs.jsonl.part",
            log_path=partial_dir / "ffmpeg.log",
        )

    def commit_partial(self, paths: EpisodePaths) -> None:
        if not paths.partial_dir.exists():
            raise FileNotFoundError("partial directory missing")
        paths.final_dir.parent.mkdir(parents=True, exist_ok=True)
        paths.partial_dir.rename(paths.final_dir)
        (paths.final_dir / "video.mp4.part").rename(paths.final_dir / "video.mp4")
        (paths.final_dir / "meta.json.part").rename(paths.final_dir / "meta.json")
        inputs_part = paths.final_dir / "inputs.jsonl.part"
        if inputs_part.exists():
            inputs_part.rename(paths.final_dir / "inputs.jsonl")

    def delete_partial(self, paths: EpisodePaths) -> None:
        if paths.partial_dir.exists():
            shutil.rmtree(paths.partial_dir, ignore_errors=True)


    def preserve_log(self, paths: EpisodePaths, reason: str) -> None:
        if not paths.log_path.exists():
            return
        self.failures_dir.mkdir(parents=True, exist_ok=True)
        safe_reason = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in reason)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = self.failures_dir / f"ep_{paths.id_str}_{timestamp}_{safe_reason}.log"
        shutil.copy2(paths.log_path, dest)

    def append_index(self, entry: Dict[str, object]) -> None:
        with self.index_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    @staticmethod
    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _scan_next_episode_id(self) -> int:
        if not self.episodes_dir.exists():
            return 1
        max_id = 0
        for path in self.episodes_dir.iterdir():
            if not path.is_dir():
                continue
            try:
                value = int(path.name)
            except ValueError:
                continue
            if value > max_id:
                max_id = value
        return max_id + 1
