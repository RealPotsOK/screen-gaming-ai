import json
import subprocess
from pathlib import Path
from typing import List, Tuple


def ffprobe_video_info(video_path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate,nb_frames,duration,width,height",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    return streams[0] if streams else {}


def extract_frames(video_path: Path, out_dir: Path, fps: int) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / "%06d.jpg"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps}",
        "-q:v",
        "3",
        str(pattern),
    ]
    subprocess.run(cmd, check=True)
    return sorted(out_dir.glob("*.jpg"))


def frame_stack(paths: List[Path], index: int, stack: int) -> List[Path]:
    start = max(0, index - stack + 1)
    window = paths[start : index + 1]
    if len(window) < stack:
        padding = [paths[0]] * (stack - len(window))
        window = padding + window
    return window
