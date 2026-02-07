import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class IngestConfig:
    dataset_root: Path
    control_port: int = 9100
    input_port: int = 9101
    stream_kind: str = "srt"
    stream_port: int = 10020
    ffmpeg_path: str = "ffmpeg"
    ffmpeg_input_flags: List[str] = field(default_factory=list)
    ffmpeg_output_flags: List[str] = field(default_factory=list)
    ffmpeg_stop_timeout_sec: float = 10.0
    min_file_bytes: int = 1024


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ubuntu stream receiver")
    parser.add_argument("--dataset", required=True, help="Dataset root directory")
    parser.add_argument("--control-port", type=int, default=9100)
    parser.add_argument("--input-port", type=int, default=9101)
    parser.add_argument("--stream-kind", choices=["srt", "udp"], default="srt")
    parser.add_argument("--stream-port", type=int, default=10020)
    parser.add_argument("--ffmpeg", dest="ffmpeg_path", default="ffmpeg")
    parser.add_argument("--ffmpeg-input-flag", action="append", default=[])
    parser.add_argument("--ffmpeg-output-flag", action="append", default=[])
    parser.add_argument("--ffmpeg-stop-timeout", type=float, default=10.0)
    parser.add_argument("--min-file-bytes", type=int, default=1024)
    return parser


def load_config_from_args(args: argparse.Namespace) -> IngestConfig:
    return IngestConfig(
        dataset_root=Path(args.dataset),
        control_port=args.control_port,
        input_port=args.input_port,
        stream_kind=args.stream_kind,
        stream_port=args.stream_port,
        ffmpeg_path=args.ffmpeg_path,
        ffmpeg_input_flags=list(args.ffmpeg_input_flag or []),
        ffmpeg_output_flags=list(args.ffmpeg_output_flag or []),
        ffmpeg_stop_timeout_sec=args.ffmpeg_stop_timeout,
        min_file_bytes=args.min_file_bytes,
    )
