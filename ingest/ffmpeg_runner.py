import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class FfmpegProcess:
    popen: subprocess.Popen
    log_handle: Optional[object]


def build_input_url(kind: str, port: int) -> str:
    if kind == "srt":
        return f"srt://0.0.0.0:{port}?mode=listener&latency=50"
    if kind == "udp":
        return f"udp://0.0.0.0:{port}?fifo_size=1000000&overrun_nonfatal=1"
    raise ValueError(f"Unsupported stream kind: {kind}")


def build_ffmpeg_command(
    ffmpeg_path: str,
    input_url: str,
    output_path: Path,
    input_flags: List[str],
    output_flags: List[str],
) -> List[str]:
    cmd = [ffmpeg_path, "-y", "-i", input_url]
    cmd.extend(input_flags)
    cmd.extend(["-c:v", "copy"])
    has_format_flag = False
    for idx, flag in enumerate(output_flags):
        if flag in ("-f", "-format"):
            has_format_flag = True
            break
    if not has_format_flag and str(output_path).endswith(".mp4.part"):
        cmd.extend(["-f", "mp4"])
    cmd.extend(output_flags)
    cmd.append(str(output_path))
    return cmd


def spawn_ffmpeg(
    ffmpeg_path: str,
    input_url: str,
    output_path: Path,
    log_path: Path,
    input_flags: List[str],
    output_flags: List[str],
) -> FfmpegProcess:
    log_handle = log_path.open("ab")
    cmd = build_ffmpeg_command(ffmpeg_path, input_url, output_path, input_flags, output_flags)
    popen = subprocess.Popen(
        cmd,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    return FfmpegProcess(popen=popen, log_handle=log_handle)


def stop_ffmpeg(
    process: FfmpegProcess,
    timeout_sec: float,
    force: bool = False,
    progress_cb=None,
) -> int:
    popen = process.popen
    if popen.poll() is not None:
        _close_log(process)
        return popen.returncode or 0

    if force:
        popen.send_signal(signal.SIGTERM)
    else:
        popen.send_signal(signal.SIGINT)

    try:
        start = time.monotonic()
        while True:
            if popen.poll() is not None:
                break
            elapsed = time.monotonic() - start
            if progress_cb:
                progress_cb(elapsed, timeout_sec)
            if elapsed >= timeout_sec:
                popen.kill()
                popen.wait(timeout=2)
                break
            time.sleep(0.25)
    finally:
        _close_log(process)

    return popen.returncode or 0


def _close_log(process: FfmpegProcess) -> None:
    handle = process.log_handle
    if handle:
        try:
            handle.flush()
        except Exception:
            pass
        try:
            os.fsync(handle.fileno())
        except Exception:
            pass
        try:
            handle.close()
        except Exception:
            pass
        process.log_handle = None
