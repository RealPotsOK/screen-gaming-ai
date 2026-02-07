import argparse
import json
from collections import Counter
from pathlib import Path


def load_manifest(path: Path):
    records = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def summarize(records):
    move_counts = Counter()
    button_counts = Counter()
    gaps = []
    last_t = None
    for rec in records:
        move_counts[rec["move"]] += 1
        for idx, val in enumerate(rec["buttons"]):
            if val:
                button_counts[idx] += 1
        t_ms = rec["t_ms"]
        if last_t is not None:
            gaps.append(t_ms - last_t)
        last_t = t_ms
    return move_counts, button_counts, gaps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--render_debug", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    manifest_path = dataset_root / "manifests" / "train.jsonl"
    records = load_manifest(manifest_path)
    if not records:
        print("No records found in", manifest_path)
        return

    move_counts, button_counts, gaps = summarize(records)
    print("Samples:", len(records))
    print("Move distribution:", dict(move_counts))
    print("Button positives:", dict(button_counts))
    if gaps:
        print("Gap ms min/avg/max:", min(gaps), sum(gaps) / len(gaps), max(gaps))

    if args.render_debug:
        out_path = dataset_root / "debug_samples.jsonl"
        with out_path.open("w", encoding="utf-8") as handle:
            for rec in records[:200]:
                handle.write(json.dumps(rec) + "\n")
        print("Wrote debug samples to", out_path)


if __name__ == "__main__":
    main()
