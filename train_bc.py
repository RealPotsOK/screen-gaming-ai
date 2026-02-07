import argparse
import hashlib
import json
import logging
import os
import random
import shutil
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data.augment import build_augmentations, build_eval_transforms
from data.dataset import EpisodeDataset
from models.bc_cnn_gru import BcCnnGru


def _episode_id_from_record(record):
    if "episode_id" in record:
        return record["episode_id"]
    frames = record.get("frames", [])
    if frames:
        p = Path(frames[0])
        for part in p.parts[::-1]:
            if part.isdigit():
                return int(part)
    return None


def _summarize_dxdy(records, max_samples=50000):
    dxs = []
    dys = []
    for rec in records[:max_samples]:
        dxs.append(float(rec.get("dx", 0.0)))
        dys.append(float(rec.get("dy", 0.0)))

    def stats(vals):
        if not vals:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "zeros": 0, "zero_pct": 0.0}
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals))
        std = var ** 0.5
        zeros = sum(1 for v in vals if abs(v) < 1e-6)
        return {
            "mean": mean,
            "std": std,
            "min": min(vals),
            "max": max(vals),
            "zeros": zeros,
            "zero_pct": zeros / len(vals),
        }

    return {"dx": stats(dxs), "dy": stats(dys), "count": len(dxs)}


def _fingerprint_frame(path: Path):
    try:
        with path.open("rb") as handle:
            data = handle.read(4096)
        h = hashlib.md5(data).hexdigest()
        return f"{path.stat().st_size}:{h}"
    except Exception:
        return "error"


def _export_samples(records, indices, out_dir: Path, split: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx in indices:
        rec = records[idx]
        eid = _episode_id_from_record(rec)
        frames = rec.get("frames", [])
        for f_idx, frame_path in enumerate(frames):
            src = Path(frame_path)
            if not src.exists():
                continue
            name = f"{split}_ep{eid}_idx{idx}_f{f_idx}{src.suffix}"
            dst = out_dir / name
            shutil.copy2(src, dst)


def _diagnostics(train_ds, val_ds, train_loader, val_loader, diag_dir: Path, logger):
    diag_dir.mkdir(parents=True, exist_ok=True)
    images_dir = diag_dir / "images"
    diag = {}

    train_records = train_ds.records
    val_records = val_ds.records

    train_ids = [_episode_id_from_record(r) for r in train_records]
    val_ids = [_episode_id_from_record(r) for r in val_records]
    train_id_set = {i for i in train_ids if i is not None}
    val_id_set = {i for i in val_ids if i is not None}
    overlap = train_id_set & val_id_set

    diag["train_len"] = len(train_records)
    diag["val_len"] = len(val_records)
    diag["train_episode_ids"] = list(train_id_set)[:20]
    diag["val_episode_ids"] = list(val_id_set)[:20]
    diag["overlap_count"] = len(overlap)
    diag["overlap_ids"] = list(overlap)

    logger.info("train_len=%s val_len=%s", len(train_records), len(val_records))
    logger.info("train_episode_ids(sample)=%s", diag["train_episode_ids"])
    logger.info("val_episode_ids(sample)=%s", diag["val_episode_ids"])
    logger.info("episode overlap=%s", len(overlap))

    if overlap:
        raise RuntimeError(f"train/val overlap detected: {sorted(list(overlap))}")

    diag["dxdy_stats_train"] = _summarize_dxdy(train_records)
    diag["dxdy_stats_val"] = _summarize_dxdy(val_records)
    logger.info("dx/dy stats (train): %s", diag["dxdy_stats_train"])
    logger.info("dx/dy stats (val): %s", diag["dxdy_stats_val"])

    logger.info(
        "train_loader batch_size=%s shuffle=%s sampler=%s",
        train_loader.batch_size,
        getattr(train_loader, "shuffle", None),
        type(train_loader.sampler).__name__,
    )
    logger.info(
        "val_loader batch_size=%s shuffle=%s sampler=%s",
        val_loader.batch_size,
        getattr(val_loader, "shuffle", None),
        type(val_loader.sampler).__name__,
    )

    for split_name, records in ("train", train_records), ("val", val_records):
        if not records:
            continue
        k = min(20, len(records))
        indices = random.sample(range(len(records)), k=k)
        fps = []
        for idx in indices:
            frames = records[idx].get("frames", [])
            if frames:
                fps.append(_fingerprint_frame(Path(frames[0])))
        uniq = len(set(fps))
        logger.info("%s fingerprint unique %s/%s", split_name, uniq, len(fps))
        diag[f"{split_name}_fingerprints"] = {"unique": uniq, "total": len(fps)}

        _export_samples(records, indices[:8], images_dir / split_name, split_name)

    (diag_dir / "diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    logger.info("diagnostics written to %s", diag_dir)


def run_epoch(model, loader, optimizer, device, train: bool, debug: bool = False, epoch: int = 0, split: str = "train"):
    if train:
        model.train()
    else:
        model.eval()

    mse = nn.MSELoss()

    total_loss = 0.0
    total_samples = 0
    y_hash_prev = None
    for batch_idx, (x, y_dxdy) in enumerate(loader):
        x = x.to(device)
        y_dxdy = y_dxdy.to(device)

        if debug and epoch == 0 and split == "train" and batch_idx < 2:
            logger = logging.getLogger("train_bc")
            logger.info("batch %s shapes x=%s y=%s", batch_idx, tuple(x.shape), tuple(y_dxdy.shape))
            logger.info("y sample: %s", y_dxdy[:5].detach().cpu().numpy())
            y_hash = float(y_dxdy.mean().item())
            if y_hash_prev is not None:
                logger.info("y mean batch0=%.6f batch1=%.6f", y_hash_prev, y_hash)
            y_hash_prev = y_hash
            if x.data_ptr() == y_dxdy.data_ptr():
                logger.warning("x and y share data pointer (unexpected)")

        with torch.set_grad_enabled(train):
            pred = model(x)
            loss = mse(pred, y_dxdy)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * x.size(0)
        total_samples += x.size(0)

        if debug and epoch == 0 and split == "train" and batch_idx < 5:
            logger = logging.getLogger("train_bc")
            logger.info("batch %s loss=%.10f", batch_idx, loss.item())

    avg_loss = total_loss / max(1, total_samples)
    if debug:
        logger = logging.getLogger("train_bc")
        logger.info("%s epoch %s sum_loss=%.6f samples=%s avg=%.10f", split, epoch + 1, total_loss, total_samples, avg_loss)
    return avg_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--debug_diag", action="store_true")
    parser.add_argument("--debug_diag_dir", default="")
    args = parser.parse_args()

    debug_env = os.environ.get("DEBUG_DIAG", "0") == "1"
    debug_diag = args.debug_diag or debug_env
    diag_dir = None
    if debug_diag:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        diag_dir = Path(args.debug_diag_dir or os.environ.get("DEBUG_DIAG_DIR", "") or (Path("runs") / "diagnostics" / ts))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required; GPU not available")

    dataset_root = Path(args.dataset_root)
    train_manifest = dataset_root / "manifests" / "train.jsonl"
    val_manifest = dataset_root / "manifests" / "val.jsonl"

    train_ds = EpisodeDataset(train_manifest, build_augmentations(args.image_size))
    val_ds = EpisodeDataset(val_manifest, build_eval_transforms(args.image_size))

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=4)

    if debug_diag:
        _diagnostics(train_ds, val_ds, train_loader, val_loader, diag_dir, logging.getLogger("train_bc"))

    model = BcCnnGru().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val = float("inf")
    ckpt_dir = dataset_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        train_loss = run_epoch(model, train_loader, optimizer, device, train=True, debug=debug_diag, epoch=epoch, split="train")
        val_loss = run_epoch(model, val_loader, optimizer, device, train=False, debug=debug_diag, epoch=epoch, split="val")
        print(f"epoch {epoch+1} train_loss {train_loss:.4f} val_loss {val_loss:.4f}")

        torch.save(model.state_dict(), ckpt_dir / "latest.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), ckpt_dir / "policy_dxdy.pt")


if __name__ == "__main__":
    main()
