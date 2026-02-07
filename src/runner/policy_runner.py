import argparse
import json
import logging
import socket
import threading
import time
from pathlib import Path

from src.control.postprocess import ActionPostprocess, PostprocessConfig
from src.control.sender import MouseSender, SenderConfig
from data.augment import build_eval_transforms
from models.bc_cnn_gru import BcCnnGru
import torch
from PIL import Image





def _run_hotkey_server(port: int, gate_path: str, stop_event: threading.Event, logger) -> None:
    if port <= 0 or not gate_path:
        return
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", port))
    server.listen(1)
    server.settimeout(1.0)
    logger.info("hotkey server listening on 0.0.0.0:%s", port)
    while not stop_event.is_set():
        try:
            conn, addr = server.accept()
        except socket.timeout:
            continue
        except OSError:
            break
        with conn:
            logger.info("hotkey client connected: %s", addr)
            conn_file = conn.makefile("rb")
            while not stop_event.is_set():
                line = conn_file.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line.decode("utf-8"))
                except json.JSONDecodeError:
                    continue
                if payload.get("type") == "HOTKEY" and str(payload.get("key", "")).upper() == "F9":
                    path = Path(gate_path)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("armed\n", encoding="utf-8")
                    logger.info("hotkey F9 received; gate file created: %s", gate_path)
    server.close()


def _resolve_frames_dir(frames_dir: str, logger) -> Path:
    path = Path(frames_dir)
    if path.exists():
        return path
    parent = path.parent
    if parent.exists():
        candidates = [p for p in parent.iterdir() if p.is_dir() and p.name.isdigit()]
        if candidates:
            chosen = sorted(candidates, key=lambda p: int(p.name))[-1]
            logger.warning("frames_dir %s not found; using %s", frames_dir, chosen)
            return chosen
    raise FileNotFoundError(f"frames_dir not found: {frames_dir}")


def _wait_for_file(path_str: str) -> None:
    if not path_str:
        return
    path = Path(path_str)
    while not path.exists():
        time.sleep(0.2)


def _load_latest_frames(frames_dir: Path, stack: int, transform):
    import os
    paths = sorted([p for p in os.listdir(frames_dir) if p.lower().endswith((".jpg", ".png"))])
    if len(paths) < stack:
        raise RuntimeError(f"Not enough frames in {frames_dir}; need {stack}")
    selected = paths[-stack:]
    imgs = []
    for name in selected:
        img = Image.open(frames_dir / name).convert("RGB")
        imgs.append(transform(img))
    return torch.stack(imgs, dim=0)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    logger = logging.getLogger("policy_runner")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--rate_hz", type=int, default=60)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--frames_dir", required=True)
    parser.add_argument("--stack", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--wait_for_file", default="")
    parser.add_argument("--hotkey_port", type=int, default=0)
    parser.add_argument("--max_mag", type=float, default=8.0)
    parser.add_argument("--deadzone", type=float, default=0.1)
    parser.add_argument("--ema_alpha", type=float, default=0.2)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--log", default="logs/actions.jsonl")
    parser.add_argument("--log_every", type=float, default=1.0)
    args = parser.parse_args()

    frames_dir_resolved = _resolve_frames_dir(args.frames_dir, logging.getLogger("policy_runner"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("device: %s", device)
    if device.type != "cuda":
        raise RuntimeError("CUDA is required; GPU not available")

    logger.info("loading model: %s", args.model_path)
    if not Path(args.model_path).exists():
        raise FileNotFoundError(f"model not found: {args.model_path}")

    model = BcCnnGru().to(device)
    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    logger.info("model loaded")

    transform = build_eval_transforms(args.image_size)

    logger.info("connecting to mouse agent %s:%s", args.host, args.port)
    sender = MouseSender(
        SenderConfig(
            host=args.host,
            port=args.port,
            mode="rel",
            max_rate_hz=args.rate_hz,
            log_path=Path(args.log) if args.log else None,
        )
    )
    sender.start()
    logger.info("sender started")

    stop_event = threading.Event()
    hotkey_thread = None
    if args.hotkey_port and args.wait_for_file:
        hotkey_thread = threading.Thread(
            target=_run_hotkey_server,
            args=(args.hotkey_port, args.wait_for_file, stop_event, logger),
            daemon=True,
        )
        hotkey_thread.start()

    post = ActionPostprocess(
        PostprocessConfig(
            max_magnitude=args.max_mag,
            deadzone=args.deadzone,
            ema_alpha=args.ema_alpha,
            scale=args.scale,
        )
    )

    if args.wait_for_file:
        logger.info("waiting for gate file: %s", args.wait_for_file)
    _wait_for_file(args.wait_for_file)
    logger.info("gate opened; starting inference loop")

    try:
        last = time.monotonic()
        last_log = 0.0
        while True:
            now = time.monotonic()
            dt_ms = (now - last) * 1000.0
            last = now

            frames = _load_latest_frames(frames_dir_resolved, args.stack, transform)
            frames = frames.unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(frames)[0]
            raw_dx, raw_dy = float(pred[0].item()), float(pred[1].item())

            dx, dy, clipped = post.process(raw_dx, raw_dy)
            sender.send_move(dx, dy, dt_ms=dt_ms, clip=clipped)
            if args.log_every == 0 or (time.monotonic() - last_log) >= args.log_every:
                logger.info("move dx=%.3f dy=%.3f raw_dx=%.3f raw_dy=%.3f", dx, dy, raw_dx, raw_dy)
                last_log = time.monotonic()

            sleep_s = max(0.0, (1.0 / args.rate_hz) - (time.monotonic() - now))
            time.sleep(sleep_s)
    finally:
        stop_event.set()
        sender.close()


if __name__ == "__main__":
    main()

