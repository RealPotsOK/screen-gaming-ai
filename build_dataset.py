import argparse
import json
from pathlib import Path

from config import DEFAULT_DATASET_CONFIG
from dataset_builder.action_schema import load_or_create_schema
from dataset_builder.align import align_events, parse_inputs
from dataset_builder.extract_frames import extract_frames, frame_stack
from dataset_builder.manifest import split_episodes, write_manifest
from data.mouse_labels import load_mouse_deltas, frame_times_ms, align_deltas_to_frames


def load_meta(meta_path: Path) -> dict:
    return json.loads(meta_path.read_text(encoding="utf-8"))


def build_episode(dataset_root: Path, episode_dir: Path, schema, train_hz: int, stack: int) -> list[dict]:
    inputs_path = episode_dir / "inputs.jsonl"
    video_path = episode_dir / "video.mp4"
    meta_path = episode_dir / "meta.json"

    events = parse_inputs(inputs_path.read_text(encoding="utf-8").splitlines())
    meta = load_meta(meta_path)

    frames_dir = dataset_root / "frames" / episode_dir.name
    frame_paths = extract_frames(video_path, frames_dir, train_hz)

    sample_times = frame_times_ms(len(frame_paths), train_hz)
    duration_ms = sample_times[-1] if sample_times else 0

    samples = align_events(events, schema, train_hz, duration_ms)
    mouse_events = load_mouse_deltas(inputs_path)
    dx_frame, dy_frame, _stats = align_deltas_to_frames(mouse_events, sample_times)
    records = []
    for idx, sample in enumerate(samples):
        t_ms, move_idx, buttons = sample[:3]
        if idx >= len(frame_paths):
            break
        frames = [str(p) for p in frame_stack(frame_paths, idx, stack)]
        dx = dx_frame[idx] if idx < len(dx_frame) else 0.0
        dy = dy_frame[idx] if idx < len(dy_frame) else 0.0
        records.append(
            {
                "episode_id": int(episode_dir.name),
                "t_ms": t_ms,
                "frames": frames,
                "move": move_idx,
                "buttons": buttons,
                "dx": dx,
                "dy": dy,
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--train_hz", type=int, default=DEFAULT_DATASET_CONFIG.train_hz)
    parser.add_argument("--stack", type=int, default=DEFAULT_DATASET_CONFIG.frame_stack)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    schema = load_or_create_schema(dataset_root / "action_schema.json")

    episodes_dir = dataset_root / "episodes"
    episode_ids = sorted(int(p.name) for p in episodes_dir.iterdir() if p.is_dir())
    manifest_records = {}
    for episode_id in episode_ids:
        episode_dir = episodes_dir / f"{episode_id:06d}"
        records = build_episode(dataset_root, episode_dir, schema, args.train_hz, args.stack)
        manifest_records[episode_id] = records

    train_ids, val_ids, test_ids = split_episodes(episode_ids)

    write_manifest(
        dataset_root / "manifests" / "train.jsonl",
        (record for eid in train_ids for record in manifest_records.get(eid, [])),
    )
    write_manifest(
        dataset_root / "manifests" / "val.jsonl",
        (record for eid in val_ids for record in manifest_records.get(eid, [])),
    )
    write_manifest(
        dataset_root / "manifests" / "test.jsonl",
        (record for eid in test_ids for record in manifest_records.get(eid, [])),
    )


if __name__ == "__main__":
    main()
