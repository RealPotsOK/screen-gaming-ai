import json
import logging
import signal
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from ingest.config import build_arg_parser, load_config_from_args
from ingest.episode_store import EpisodeStore
from ingest.ffmpeg_runner import build_input_url, spawn_ffmpeg, stop_ffmpeg, FfmpegProcess


STATE_IDLE = "IDLE"
STATE_RECORDING = "RECORDING"
STATE_SAVING = "SAVING"
STATE_ARMED_NEXT = "ARMED_NEXT"


@dataclass
class EpisodeSession:
    episode_id: int
    paths: Any
    started_at: str
    stream_kind: str
    stream_port: int
    capture: Dict[str, Any] = field(default_factory=dict)
    ffmpeg_proc: Optional[FfmpegProcess] = None
    inputs_handle: Optional[Any] = None


class ControlServer:
    def __init__(self, dataset_root: Path, control_port: int, default_stream_kind: str, default_stream_port: int,
                 ffmpeg_path: str, ffmpeg_input_flags, ffmpeg_output_flags, ffmpeg_stop_timeout_sec: float,
                 min_file_bytes: int, input_port: int) -> None:
        self.store = EpisodeStore(dataset_root)
        self.store.ensure_layout()
        self.store.cleanup_partials()
        self.control_port = control_port
        self.input_port = input_port
        self.default_stream_kind = default_stream_kind
        self.default_stream_port = default_stream_port
        self.ffmpeg_path = ffmpeg_path
        self.ffmpeg_input_flags = ffmpeg_input_flags
        self.ffmpeg_output_flags = ffmpeg_output_flags
        self.ffmpeg_stop_timeout_sec = ffmpeg_stop_timeout_sec
        self.min_file_bytes = min_file_bytes

        self.state = STATE_IDLE
        self.current: Optional[EpisodeSession] = None
        self.pending_error: Optional[str] = None
        self._state_lock = threading.Lock()
        self._logger = logging.getLogger("ingest.control")
        self._last_save_log = 0.0
        self._last_keys: Dict[str, bool] = {}

    def run(self) -> None:
        self._logger.info("control server listening on 0.0.0.0:%s", self.control_port)
        self._logger.info("input server listening on 0.0.0.0:%s", self.input_port)
        self._logger.info("initial state: %s", self.state)
        input_thread = threading.Thread(target=self._run_input_server, daemon=True)
        input_thread.start()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("0.0.0.0", self.control_port))
            server.listen(1)
            while True:
                conn, _addr = server.accept()
                with conn:
                    conn_file = conn.makefile("rwb")
                    try:
                        self._handle_client(conn_file)
                    finally:
                        try:
                            conn_file.close()
                        except Exception:
                            pass

    def _handle_client(self, conn_file) -> None:
        while True:
            with self._state_lock:
                self._check_ffmpeg_health()
            line = conn_file.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send(conn_file, {"type": "ERROR", "message": f"invalid json: {exc}"})
                continue

            if self.pending_error:
                self._send(conn_file, {"type": "ERROR", "message": self.pending_error})
                self.pending_error = None
                continue

            with self._state_lock:
                response = self._process_message(message)
            if response is not None:
                self._send(conn_file, response)

    def _send(self, conn_file, message: Dict[str, Any]) -> None:
        payload = (json.dumps(message) + "\n").encode("utf-8")
        conn_file.write(payload)
        conn_file.flush()

    def _process_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        msg_type = message.get("type")
        if msg_type == "PING":
            return self._ack_response()
        if msg_type == "START_EP":
            return self._handle_start(message)
        if msg_type == "COMMIT_EP":
            return self._handle_commit()
        if msg_type == "DISCARD_EP":
            return self._handle_discard()
        return {"type": "ERROR", "message": f"unknown message type: {msg_type}"}

    def _handle_start(self, message: Dict[str, Any]) -> Dict[str, Any]:
        if self.state not in (STATE_IDLE, STATE_ARMED_NEXT):
            return {"type": "ERROR", "message": f"cannot START_EP while {self.state}"}

        stream_info = message.get("stream", {}) or {}
        stream_kind = stream_info.get("kind", self.default_stream_kind)
        stream_port = int(stream_info.get("port", self.default_stream_port))
        capture = message.get("capture", {}) or {}

        episode_id = self.store.next_episode_id()
        paths = self.store.paths_for(episode_id)
        paths.partial_dir.mkdir(parents=True, exist_ok=True)
        inputs_handle = paths.inputs_part.open("ab")

        input_url = build_input_url(stream_kind, stream_port)
        ffmpeg_proc = spawn_ffmpeg(
            self.ffmpeg_path,
            input_url,
            paths.video_part,
            paths.log_path,
            self.ffmpeg_input_flags,
            self.ffmpeg_output_flags,
        )

        self.current = EpisodeSession(
            episode_id=episode_id,
            paths=paths,
            started_at=self.store.now_iso(),
            stream_kind=stream_kind,
            stream_port=stream_port,
            capture=capture,
            ffmpeg_proc=ffmpeg_proc,
            inputs_handle=inputs_handle,
        )
        self._last_keys = {}
        self._set_state(STATE_RECORDING, episode_id)
        return {"type": "ACK", "state": self.state, "episode_id": episode_id}

    def _handle_commit(self) -> Dict[str, Any]:
        if self.state != STATE_RECORDING:
            return {"type": "ERROR", "message": f"cannot COMMIT_EP while {self.state}"}
        if not self.current:
            return {"type": "ERROR", "message": "no active episode"}

        self._set_state(STATE_SAVING, self.current.episode_id if self.current else None)
        session = self.current
        save_start = time.monotonic()
        self._last_save_log = 0.0
        self._logger.info(
            "saving episode %s: waiting for ffmpeg to finalize (timeout %.1fs)",
            session.episode_id,
            self.ffmpeg_stop_timeout_sec,
        )
        exit_code = stop_ffmpeg(
            session.ffmpeg_proc,
            self.ffmpeg_stop_timeout_sec,
            force=False,
            progress_cb=self._log_save_progress,
        )
        ended_at = self.store.now_iso()
        self._close_inputs(session)

        if exit_code != 0:
            if exit_code == -signal.SIGINT:
                self._logger.info("ffmpeg exited on SIGINT")
            else:
                self._logger.warning("ffmpeg exit code %s; will validate output before failing", exit_code)

        if not session.paths.video_part.exists():
            self._fail_and_discard("video output missing")
            return {"type": "ERROR", "message": "video output missing"}

        file_size = session.paths.video_part.stat().st_size
        if file_size < self.min_file_bytes:
            self._fail_and_discard("video output too small")
            return {"type": "ERROR", "message": "video output too small"}

        if exit_code != 0 and file_size >= self.min_file_bytes:
            self._logger.warning("continuing despite ffmpeg exit code %s", exit_code)

        meta = {
            "episode_id": session.episode_id,
            "started_at": session.started_at,
            "ended_at": ended_at,
            "stream_kind": session.stream_kind,
            "stream_port": session.stream_port,
            "capture": session.capture,
            "ffmpeg_exit_code": exit_code,
            "file_size_bytes": file_size,
            "schema_version": 1,
        }
        session.paths.meta_part.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        self.store.commit_partial(session.paths)

        index_entry = {
            "episode_id": session.episode_id,
            "path": f"episodes/{session.paths.id_str}/video.mp4",
            "started_at": session.started_at,
            "ended_at": ended_at,
            "w": session.capture.get("w"),
            "h": session.capture.get("h"),
            "fps": session.capture.get("fps"),
        }
        self.store.append_index(index_entry)

        save_elapsed = time.monotonic() - save_start
        self._logger.info("saved episode %s in %.2fs", session.episode_id, save_elapsed)
        self._set_state(STATE_ARMED_NEXT, session.episode_id)
        self.current = None
        return {
            "type": "SAVED",
            "episode_id": session.episode_id,
            "path": f"dataset/episodes/{session.paths.id_str}/video.mp4",
        }

    def _handle_discard(self) -> Dict[str, Any]:
        if self.state not in (STATE_RECORDING, STATE_SAVING):
            return {"type": "ERROR", "message": f"cannot DISCARD_EP while {self.state}"}
        if not self.current:
            return {"type": "ERROR", "message": "no active episode"}

        session = self.current
        stop_ffmpeg(session.ffmpeg_proc, self.ffmpeg_stop_timeout_sec, force=True)
        self._close_inputs(session)
        self.store.delete_partial(session.paths)
        self._set_state(STATE_IDLE, session.episode_id)
        self.current = None
        return {"type": "DISCARDED", "episode_id": session.episode_id}

    def _ack_response(self) -> Dict[str, Any]:
        return {
            "type": "ACK",
            "state": self.state,
            "episode_id": self.current.episode_id if self.current else None,
        }

    def _check_ffmpeg_health(self) -> None:
        if self.state not in (STATE_RECORDING, STATE_SAVING):
            return
        if not self.current or not self.current.ffmpeg_proc:
            return
        if self.current.ffmpeg_proc.popen.poll() is None:
            return

        if self.state == STATE_RECORDING:
            stop_ffmpeg(self.current.ffmpeg_proc, self.ffmpeg_stop_timeout_sec, force=True)
            self._close_inputs(self.current)
            self.store.preserve_log(self.current.paths, "ffmpeg_exited")
            self.store.delete_partial(self.current.paths)
            self._set_state(STATE_IDLE, self.current.episode_id)
            self.current = None
            self.pending_error = "ffmpeg exited unexpectedly"

    def _fail_and_discard(self, reason: str) -> None:
        if self.current:
            self._close_inputs(self.current)
            self.store.preserve_log(self.current.paths, reason)
            self.store.delete_partial(self.current.paths)
        self._set_state(STATE_IDLE, self.current.episode_id if self.current else None)
        self.current = None
        self.pending_error = reason

    def _close_inputs(self, session: EpisodeSession) -> None:
        handle = session.inputs_handle
        if not handle:
            return
        try:
            handle.flush()
        except Exception:
            pass
        try:
            handle.close()
        except Exception:
            pass
        session.inputs_handle = None

    def _run_input_server(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("0.0.0.0", self.input_port))
            server.listen(1)
            while True:
                conn, _addr = server.accept()
                with conn:
                    conn_file = conn.makefile("rb")
                    try:
                        self._handle_input_client(conn_file)
                    finally:
                        try:
                            conn_file.close()
                        except Exception:
                            pass

    def _handle_input_client(self, conn_file) -> None:
        while True:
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
            if not isinstance(payload, dict):
                continue
            if "t_ms" not in payload:
                continue
            keys = payload.get("keys")
            if isinstance(keys, dict):
                changes = {}
                for key, value in keys.items():
                    if self._last_keys.get(key) != value:
                        changes[key] = value
                if changes:
                    self._logger.info("input keys t_ms=%s changes=%s", payload.get("t_ms"), changes)
                    self._last_keys.update(changes)
            with self._state_lock:
                if self.state != STATE_RECORDING or not self.current or not self.current.inputs_handle:
                    continue
                try:
                    self.current.inputs_handle.write(line + b"\n")
                except Exception:
                    self.pending_error = "failed to write inputs"
                    self._fail_and_discard("failed to write inputs")

    def _log_save_progress(self, elapsed: float, timeout: float) -> None:
        now = time.monotonic()
        if now - self._last_save_log < 1.0:
            return
        self._last_save_log = now
        if timeout > 0:
            pct = min(elapsed / timeout, 1.0)
        else:
            pct = 0.0
        width = 20
        filled = int(pct * width)
        bar = "#" * filled + "-" * (width - filled)
        self._logger.info(
            "saving... [%s] %d%% elapsed %.1fs/%.1fs",
            bar,
            int(pct * 100),
            elapsed,
            timeout,
        )

    def _set_state(self, new_state: str, episode_id: Optional[int]) -> None:
        if self.state == new_state:
            return
        self._logger.info("state change: %s -> %s (episode=%s)", self.state, new_state, episode_id)
        self.state = new_state


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    config = load_config_from_args(args)
    server = ControlServer(
        dataset_root=config.dataset_root,
        control_port=config.control_port,
        input_port=config.input_port,
        default_stream_kind=config.stream_kind,
        default_stream_port=config.stream_port,
        ffmpeg_path=config.ffmpeg_path,
        ffmpeg_input_flags=config.ffmpeg_input_flags,
        ffmpeg_output_flags=config.ffmpeg_output_flags,
        ffmpeg_stop_timeout_sec=config.ffmpeg_stop_timeout_sec,
        min_file_bytes=config.min_file_bytes,
    )
    server.run()


if __name__ == "__main__":
    main()
