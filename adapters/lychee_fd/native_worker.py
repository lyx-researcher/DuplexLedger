#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import io
import json
import queue
import sys
import threading
import time
import traceback
from typing import Any

import numpy as np
import requests
import soundfile as sf


PROTOCOL_STDOUT = sys.stdout
sys.stdout = sys.stderr


def decode_samples(value: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(value), dtype="<f4").astype(np.float32, copy=True)


def encode_samples(samples: np.ndarray) -> str:
    return base64.b64encode(np.asarray(samples, dtype="<f4").reshape(-1).tobytes()).decode("ascii")


def wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(samples, dtype=np.float32), sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


class LycheeFDBridge:
    def __init__(
        self,
        endpoint: str,
        sample_rate: int,
        chunk_ms: int,
        infer_window_ms: int,
        prompt_voice: str,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.sample_rate = sample_rate
        self.frame_samples = round(sample_rate * chunk_ms / 1000)
        self.infer_window_ms = infer_window_ms
        self.prompt_voice = prompt_voice
        self.http = requests.Session()
        self.started = 0.0
        self.session_id: str | None = None
        self.audio: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.output_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.sse_thread: threading.Thread | None = None
        self.sse_response: requests.Response | None = None
        self.pcm_rounds: set[int] = set()
        self.closed = False
        self.upload_queue: queue.Queue[tuple[bytes, int, str]] = queue.Queue(maxsize=32)
        self.upload_thread: threading.Thread | None = None
        self.upload_exception: str | None = None

    def now(self) -> float:
        return max(0.0, time.monotonic() - self.started)

    def _append_event(self, event: dict[str, Any]) -> None:
        with self.output_lock:
            self.events.append(event)

    def _append_audio(self, chunk: dict[str, Any]) -> None:
        with self.output_lock:
            self.audio.append(chunk)

    def start(self, prompt: str | None) -> None:
        self.started = time.monotonic()
        self.closed = False
        payload = {
            "prompt_voice": self.prompt_voice,
            "infer_window_ms": self.infer_window_ms,
            "strict_infer_window": True,
            "incremental_backend": "auto",
            "stage_timing_log": True,
            "control_prob_trace_log": True,
        }
        response = self.http.post(f"{self.endpoint}/api/realtime/session/start", json=payload, timeout=120.0)
        response.raise_for_status()
        metadata = response.json()
        self.session_id = str(metadata["session_id"])
        self._append_event(
            {
                "type": "session_started",
                "t": self.now(),
                "endpoint": self.endpoint,
                "server_session": metadata,
                "prompt_transport": "native_fixed_system_prompt_metadata",
                "prompt_requested": bool(prompt),
                "prompt_applied": False,
                "requested_system_prompt": prompt,
                "effective_system_prompt": "You are a helpful assistant.",
            }
        )
        self.stop_event.clear()
        self.upload_exception = None
        self.upload_thread = threading.Thread(target=self._upload_chunks, name="lychee-fd-uploader", daemon=True)
        self.upload_thread.start()
        self.sse_thread = threading.Thread(target=self._receive_events, name="lychee-fd-sse", daemon=True)
        self.sse_thread.start()

    def _upload_chunks(self) -> None:
        http = requests.Session()
        try:
            while not self.stop_event.is_set() or not self.upload_queue.empty():
                try:
                    payload, sent_epoch_ms, label = self.upload_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    if self.session_id is None:
                        raise RuntimeError("Lychee-FD session disappeared before chunk upload")
                    response = http.post(
                        f"{self.endpoint}/api/realtime/session/{self.session_id}/chunk",
                        data=payload,
                        headers={
                            "Content-Type": "audio/wav",
                            "X-Client-Chunk-Sent-Epoch-Ms": str(sent_epoch_ms),
                        },
                        timeout=120.0,
                    )
                    response.raise_for_status()
                    self._append_event(
                        {
                            "type": "input_chunk_ack",
                            "t": self.now(),
                            "label": label,
                            "client_sent_epoch_ms": sent_epoch_ms,
                            "upload_queue_depth": self.upload_queue.qsize(),
                        }
                    )
                except Exception as exc:
                    self.upload_exception = repr(exc)
                    self._append_event({"type": "input_chunk_upload_error", "t": self.now(), "error": repr(exc)})
                finally:
                    self.upload_queue.task_done()
        finally:
            http.close()

    def _receive_events(self) -> None:
        if self.session_id is None:
            return
        event_name = "message"
        data_lines: list[str] = []
        try:
            with self.http.get(
                f"{self.endpoint}/api/realtime/session/{self.session_id}/events",
                headers={"Accept": "text/event-stream"},
                stream=True,
                timeout=(30.0, None),
            ) as response:
                self.sse_response = response
                response.raise_for_status()
                for raw_line in response.iter_lines(decode_unicode=True):
                    if self.stop_event.is_set():
                        break
                    line = raw_line or ""
                    if not line:
                        if data_lines:
                            self._handle_sse_event(event_name, "\n".join(data_lines))
                        event_name = "message"
                        data_lines = []
                    elif line.startswith("event:"):
                        event_name = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
        except Exception as exc:
            if not self.stop_event.is_set():
                self._append_event({"type": "sse_exception", "t": self.now(), "error": repr(exc)})
        finally:
            self.sse_response = None

    def _handle_sse_event(self, event_name: str, data: str) -> None:
        event_time = self.now()
        try:
            payload = json.loads(data) if data else {}
        except json.JSONDecodeError:
            payload = {"raw_data": data}
        if not isinstance(payload, dict):
            payload = {"payload": payload}
        payload.setdefault("type", event_name)
        payload["t"] = event_time
        payload["sse_event"] = event_name
        round_id = int(payload.get("round_id", -1)) if str(payload.get("round_id", "-1")).lstrip("-").isdigit() else -1
        if event_name == "audio_chunk_pcm" and payload.get("pcm_b64"):
            pcm = np.frombuffer(base64.b64decode(str(payload["pcm_b64"])), dtype="<i2").astype(np.float32) / 32768.0
            if pcm.size:
                self.pcm_rounds.add(round_id)
                self._append_audio(
                    {
                        "t": event_time,
                        "sample_rate": int(payload.get("sample_rate") or 24000),
                        "pcm_f32": encode_samples(pcm),
                    }
                )
        elif event_name == "audio_chunk" and payload.get("wav_b64"):
            if round_id not in self.pcm_rounds:
                wav_data = base64.b64decode(str(payload["wav_b64"]))
                pcm, sample_rate = sf.read(io.BytesIO(wav_data), dtype="float32", always_2d=True)
                mono = pcm.mean(axis=1)
                if mono.size:
                    self._append_audio(
                        {"t": event_time, "sample_rate": int(sample_rate), "pcm_f32": encode_samples(mono)}
                    )
            else:
                payload["audio_capture"] = "ignored_duplicate_complete_wav_after_incremental_pcm"
        if event_name == "audio_interrupt":
            self._append_event(
                {
                    "type": "stop_tts",
                    "t": event_time,
                    "reason": payload.get("reason") or "lychee_audio_interrupt",
                    "round_id": payload.get("round_id"),
                }
            )
        self._append_event(payload)

    def send_audio(self, samples: np.ndarray, label: str, markers: dict[str, float] | None = None) -> None:
        if self.session_id is None:
            raise RuntimeError("Lychee-FD realtime session has not started")
        segment_start = self.now()
        self._append_event({"type": "input_segment_start", "t": segment_start, "label": label})
        pending_markers = sorted((max(0.0, float(offset)), str(name)) for name, offset in (markers or {}).items())
        marker_index = 0
        frame_count = 0
        for start in range(0, samples.size, self.frame_samples):
            frame = np.asarray(samples[start : start + self.frame_samples], dtype=np.float32)
            if frame.size == 0:
                continue
            frame_sent = self.now()
            self.upload_queue.put(
                (wav_bytes(frame, self.sample_rate), int(time.time() * 1000), label),
                timeout=120.0,
            )
            frame_start_s = start / self.sample_rate
            frame_end_s = (start + frame.size) / self.sample_rate
            while marker_index < len(pending_markers) and pending_markers[marker_index][0] <= frame_end_s:
                offset_s, marker = pending_markers[marker_index]
                self._append_event(
                    {
                        "type": "input_marker",
                        "t": frame_sent + min(frame.size / self.sample_rate, max(0.0, offset_s - frame_start_s)),
                        "label": label,
                        "marker": marker,
                        "offset_s": offset_s,
                    }
                )
                marker_index += 1
            frame_count += 1
            target = segment_start + min(samples.size, start + frame.size) / self.sample_rate
            remaining = target - self.now()
            if remaining > 0:
                time.sleep(remaining)
        segment_end = self.now()
        self._append_event(
            {
                "type": "input_segment",
                "t": segment_end,
                "label": label,
                "frames": frame_count,
                "duration_s": samples.size / self.sample_rate,
                "actual_duration_s": segment_end - segment_start,
                "upload_queue_depth": self.upload_queue.qsize(),
                "upload_exception": self.upload_exception,
            }
        )

    def advance(self, duration_s: float) -> None:
        if duration_s <= 0:
            return
        self.send_audio(np.zeros(max(1, round(duration_s * self.sample_rate)), dtype=np.float32), "scheduler_silence")

    def close(self) -> None:
        if self.session_id is None or self.closed:
            return
        try:
            self.upload_queue.join()
            response = self.http.post(
                f"{self.endpoint}/api/realtime/session/{self.session_id}/stop",
                timeout=30.0,
            )
            response.raise_for_status()
        finally:
            self.stop_event.set()
            if self.sse_response is not None:
                self.sse_response.close()
            if self.sse_thread is not None:
                self.sse_thread.join(timeout=10.0)
            if self.upload_thread is not None:
                self.upload_thread.join(timeout=10.0)
            self._append_event({"type": "session_closed", "t": self.now()})
            self.http.close()
            self.closed = True

    def cancel_response(self, reason: str = "protocol_cancel_response") -> bool:
        if self.session_id is None or self.closed:
            return False
        response = self.http.post(
            f"{self.endpoint}/api/realtime/session/{self.session_id}/interrupt",
            json={"reason": reason},
            timeout=30.0,
        )
        response.raise_for_status()
        self._append_event({"type": "stop_tts", "t": self.now(), "reason": reason})
        self._append_event(
            {
                "type": "native_response_cancelled",
                "t": self.now(),
                "session_reset": False,
                "server_abort": response.json(),
            }
        )
        return True

    def drain(self, **fields: Any) -> dict[str, Any]:
        time.sleep(0.01)
        with self.output_lock:
            audio = self.audio
            events = self.events
            self.audio = []
            self.events = []
        return {"ok": True, "worker_time": self.now(), "audio": audio, "events": events, **fields}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Native Lychee-FD realtime API worker for DuplexLedger.")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--chunk-ms", type=int, default=80)
    parser.add_argument("--infer-window-ms", type=int, default=400)
    parser.add_argument("--prompt-voice", default="male")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bridge = LycheeFDBridge(
        args.endpoint,
        args.sample_rate,
        args.chunk_ms,
        args.infer_window_ms,
        args.prompt_voice,
    )
    for line in sys.stdin:
        try:
            request = json.loads(line)
            command = request.get("command")
            if command == "start":
                bridge.start(request.get("prompt"))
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
                bridge._append_event(
                    {
                        "type": "end_user_event_local",
                        "t": bridge.now(),
                        "semantic_turn_end": bool(request.get("semantic_turn_end")),
                        "response_required": bool(request.get("response_required")),
                    }
                )
                response = bridge.drain(native_marker=False)
            elif command == "cancel_response":
                response = bridge.drain(cancelled=bridge.cancel_response())
            elif command == "health":
                response = bridge.drain(
                    health={
                        "connected": bridge.session_id is not None
                        and not bridge.stop_event.is_set()
                        and not bridge.closed
                    }
                )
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
