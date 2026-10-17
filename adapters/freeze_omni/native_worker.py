#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import ssl
import sys
import threading
import time
import traceback
import urllib.request
import uuid
from typing import Any

import numpy as np
import socketio


PROTOCOL_STDOUT = sys.stdout
sys.stdout = sys.stderr


def decode_samples(value: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(value), dtype="<f4").astype(np.float32, copy=True)


def encode_samples(samples: np.ndarray) -> str:
    return base64.b64encode(np.asarray(samples, dtype="<f4").reshape(-1).tobytes()).decode("ascii")


class FreezeOmniBridge:
    def __init__(self, endpoint: str, sample_rate: int, chunk_ms: int) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.sample_rate = sample_rate
        self.chunk_samples = max(1, round(sample_rate * chunk_ms / 1000))
        self.chunk_ms = chunk_ms
        self.output_sample_rate = 24000
        self.started = 0.0
        self.session_id: str | None = None
        self.audio: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.output_lock = threading.Lock()
        self.prompt_ready = threading.Event()
        self.rejected = threading.Event()
        self.sio = socketio.Client(ssl_verify=False, reconnection=False, request_timeout=30.0, logger=False, engineio_logger=False)
        self.sio.on("connect", self._on_connect)
        self.sio.on("disconnect", self._on_disconnect)
        self.sio.on("prompt_success", self._on_prompt_success)
        self.sio.on("too_many_users", self._on_too_many_users)
        self.sio.on("audio", self._on_audio)
        self.sio.on("stop_tts", self._on_stop_tts)
        self.sio.on("out_time", self._on_out_time)

    def now(self) -> float:
        return max(0.0, time.monotonic() - self.started)

    def _on_connect(self) -> None:
        self._append_event({"type": "connected", "t": self.now(), "endpoint": self.endpoint})

    def _on_disconnect(self) -> None:
        self._append_event({"type": "disconnected", "t": self.now()})

    def _on_prompt_success(self, data: Any = None) -> None:
        self._append_event({"type": "prompt_success", "t": self.now()})
        self.prompt_ready.set()

    def _on_too_many_users(self, data: Any = None) -> None:
        self._append_event({"type": "too_many_users", "t": self.now()})
        self.rejected.set()

    def _on_audio(self, data: Any) -> None:
        payload = data if isinstance(data, bytes) else bytes(data)
        pcm = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
        event_time = self.now()
        self._append_event({"type": "audio_packet", "t": event_time, "bytes": len(payload), "samples": int(pcm.size)})
        if pcm.size:
            self._append_audio(
                {
                    "t": event_time,
                    "sample_rate": self.output_sample_rate,
                    "pcm_f32": encode_samples(pcm),
                }
            )

    def _on_stop_tts(self, data: Any = None) -> None:
        self._append_event({"type": "stop_tts", "t": self.now()})

    def _on_out_time(self, data: Any = None) -> None:
        self._append_event({"type": "server_timeout", "t": self.now()})

    def _append_event(self, event: dict[str, Any]) -> None:
        with self.output_lock:
            self.events.append(event)

    def _append_audio(self, chunk: dict[str, Any]) -> None:
        with self.output_lock:
            self.audio.append(chunk)

    def start(self, sample_id: str, prompt: str | None) -> None:
        self.started = time.monotonic()
        self.session_id = f"freeze-omni-{sample_id}-{uuid.uuid4().hex[:8]}"
        ssl._create_default_https_context = ssl._create_unverified_context
        prompt_text = prompt or "You are a helpful voice assistant. Remember this conversation and answer briefly."
        for attempt in range(1, 3):
            self.prompt_ready.clear()
            self.rejected.clear()
            self.sio.connect(self.endpoint, transports=["websocket"], wait_timeout=30.0)
            self.sio.emit("prompt_text", prompt_text)
            if self.prompt_ready.wait(30.0):
                break
            if self.rejected.is_set():
                raise ConnectionRefusedError("Freeze-Omni server has no free session slot")
            self._append_event({"type": "prompt_ack_timeout", "t": self.now(), "attempt": attempt})
            if self.sio.connected:
                self.sio.disconnect()
        else:
            raise TimeoutError("Freeze-Omni did not acknowledge prompt_text after 2 clean-session attempts")
        self.sio.emit("recording-started")
        self._append_event({"type": "recording_started", "t": self.now(), "scope": "session_start_only"})

    def send_audio(self, samples: np.ndarray, label: str, markers: dict[str, float] | None = None) -> None:
        segment_start = self.now()
        self._append_event({"type": "input_segment_start", "t": segment_start, "label": label})
        pending_markers = sorted(
            (max(0.0, float(offset)), str(name)) for name, offset in (markers or {}).items()
        )
        marker_index = 0
        frame_count = 0
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
        for start in range(0, pcm.size, self.chunk_samples):
            if not self.sio.connected:
                raise ConnectionError("Freeze-Omni Socket.IO session disconnected")
            frame = pcm[start : start + self.chunk_samples]
            if frame.size < self.chunk_samples:
                frame = np.pad(frame, (0, self.chunk_samples - frame.size))
            frame_sent = self.now()
            raw = frame.tobytes()
            self.sio.emit("audio", json.dumps({"sample_rate": self.sample_rate, "audio": list(raw)}))
            frame_start_s = start / self.sample_rate
            frame_end_s = (start + self.chunk_samples) / self.sample_rate
            while marker_index < len(pending_markers) and pending_markers[marker_index][0] <= frame_end_s:
                offset_s, marker = pending_markers[marker_index]
                marker_time = frame_sent + min(self.chunk_ms / 1000, max(0.0, offset_s - frame_start_s))
                self._append_event(
                    {
                        "type": "input_marker",
                        "t": marker_time,
                        "label": label,
                        "marker": marker,
                        "offset_s": offset_s,
                    }
                )
                marker_index += 1
            frame_count += 1
            time.sleep(self.chunk_ms / 1000)
        segment_end = self.now()
        self._append_event(
            {
                "type": "input_segment",
                "t": segment_end,
                "label": label,
                "frames": frame_count,
                "duration_s": frame_count * self.chunk_ms / 1000,
                "actual_duration_s": segment_end - segment_start,
            }
        )
        time.sleep(0.01)

    def advance(self, duration_s: float) -> None:
        if duration_s <= 0:
            return
        frames = max(1, int(np.ceil(max(0.0, duration_s) * self.sample_rate / self.chunk_samples)))
        self.send_audio(np.zeros(frames * self.chunk_samples, dtype=np.float32), "scheduler_silence")

    def end_user_event(self, semantic_turn_end: bool, response_required: bool) -> bool:
        native_marker = semantic_turn_end and response_required
        if native_marker:
            self.sio.emit("recording-stopped")
        self._append_event(
            {
                "type": "recording_stopped" if native_marker else "end_user_event_local",
                "t": self.now(),
                "semantic_turn_end": semantic_turn_end,
                "response_required": response_required,
                "endpoint_strategy": "guarded_forced_endpoint" if native_marker else "local_only",
            }
        )
        return native_marker

    def cancel_response(self) -> bool:
        result = self.sio.call("cancel-response", timeout=30.0)
        acknowledged = isinstance(result, dict) and bool(result.get("ok"))
        self._append_event(
            {
                "type": "cancel_response_ack",
                "t": self.now(),
                "acknowledged": acknowledged,
                "result": result,
            }
        )
        return acknowledged

    def health(self) -> dict[str, Any]:
        context = ssl._create_unverified_context()
        with urllib.request.urlopen(f"{self.endpoint}/healthz", context=context, timeout=10.0) as response:
            return json.loads(response.read().decode("utf-8"))

    def close(self) -> None:
        if not self.sio.connected:
            return
        state: dict[str, Any] = {}

        def disconnect() -> None:
            try:
                self.sio.disconnect()
            except Exception as exc:
                state["error"] = repr(exc)

        thread = threading.Thread(target=disconnect, daemon=True)
        thread.start()
        thread.join(10.0)
        if thread.is_alive():
            self._append_event({"type": "disconnect_timeout", "t": self.now()})
            self.sio.eio.disconnect(abort=True, reason="duplexledger_worker_shutdown")
        elif state.get("error"):
            self._append_event({"type": "disconnect_error", "t": self.now(), "error": state["error"]})

    def drain(self, **fields: Any) -> dict[str, Any]:
        with self.output_lock:
            audio = self.audio
            events = self.events
            self.audio = []
            self.events = []
        response = {"ok": True, "worker_time": self.now(), "audio": audio, "events": events, **fields}
        return response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Native Freeze-Omni protocol worker for DuplexLedger.")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--chunk-ms", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bridge = FreezeOmniBridge(args.endpoint, args.sample_rate, args.chunk_ms)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            command = request.get("command")
            if command == "start":
                bridge.start(str(request.get("sample_id") or "sample"), request.get("prompt"))
                response = bridge.drain(session_id=bridge.session_id)
            elif command == "send_audio":
                bridge.send_audio(
                    decode_samples(str(request["pcm_f32"])),
                    str(request.get("label") or "audio"),
                    request.get("markers"),
                )
                response = bridge.drain()
            elif command == "advance":
                bridge.advance(float(request.get("duration_s", 0.0)))
                response = bridge.drain()
            elif command == "end_user_event":
                marker = bridge.end_user_event(bool(request.get("semantic_turn_end")), bool(request.get("response_required")))
                response = bridge.drain(native_marker=marker)
            elif command == "cancel_response":
                cancelled = bridge.cancel_response()
                response = bridge.drain(cancelled=cancelled)
            elif command == "health":
                response = bridge.drain(health=bridge.health())
            elif command == "close":
                bridge.close()
                response = bridge.drain()
            elif command == "shutdown":
                bridge.close()
                response = bridge.drain()
                PROTOCOL_STDOUT.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
                PROTOCOL_STDOUT.flush()
                break
            else:
                raise ValueError(f"Unsupported command: {command}")
        except Exception as exc:
            response = {"ok": False, "error": repr(exc), "traceback": traceback.format_exc()}
        PROTOCOL_STDOUT.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
        PROTOCOL_STDOUT.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
