import json
import queue
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.control.protocol import encode_message, make_hello, make_move, make_ping


@dataclass
class SenderConfig:
    host: str
    port: int
    mode: str = "rel"
    max_rate_hz: int = 60
    heartbeat_hz: int = 1
    reconnect_min: float = 0.5
    reconnect_max: float = 2.0
    socket_timeout: float = 5.0
    queue_size: int = 512
    log_path: Optional[Path] = None


class MouseSender:
    def __init__(self, config: SenderConfig) -> None:
        self.config = config
        self._queue: queue.Queue[dict] = queue.Queue(maxsize=config.queue_size)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._stop = threading.Event()
        self._seq = 0
        self._log_handle = None

    def start(self) -> None:
        if self.config.log_path:
            self.config.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = self.config.log_path.open("a", encoding="utf-8")
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        if self._log_handle:
            self._log_handle.close()
            self._log_handle = None

    def send_move(self, dx: float, dy: float, dt_ms: float, conf: Optional[float] = None, clip: Optional[bool] = None) -> None:
        message = make_move(
            seq=self._next_seq(),
            mode=self.config.mode,
            dx=dx,
            dy=dy,
            dt_ms=dt_ms,
            conf=conf,
            clip=clip,
        )
        self._enqueue(message)

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _enqueue(self, message: dict) -> None:
        try:
            self._queue.put_nowait(message)
        except queue.Full:
            # Drop oldest to keep latest actions
            try:
                _ = self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait(message)

    def _run(self) -> None:
        backoff = self.config.reconnect_min
        while not self._stop.is_set():
            try:
                with socket.create_connection((self.config.host, self.config.port), timeout=self.config.socket_timeout) as sock:
                    sock.settimeout(self.config.socket_timeout)
                    self._send(sock, make_hello("1", self.config.mode, self.config.max_rate_hz))
                    backoff = self.config.reconnect_min
                    self._send_loop(sock)
            except Exception:
                time.sleep(backoff)
                backoff = min(self.config.reconnect_max, backoff * 1.5)

    def _send_loop(self, sock: socket.socket) -> None:
        last_ping = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if now - last_ping >= 1.0 / max(1, self.config.heartbeat_hz):
                self._send(sock, make_ping(self._next_seq()))
                last_ping = now

            try:
                message = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            self._send(sock, message)

    def _send(self, sock: socket.socket, message: dict) -> None:
        payload = encode_message(message)
        sock.sendall(payload)
        if self._log_handle:
            self._log_handle.write(json.dumps(message) + "\n")
            self._log_handle.flush()
