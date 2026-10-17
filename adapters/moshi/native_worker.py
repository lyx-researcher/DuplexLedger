#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
import traceback
import uuid
from typing import Any

import aiohttp
import numpy as np
import sphn


PROTOCOL_STDOUT = sys.stdout
sys.stdout = sys.stderr


def decode_samples(value: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(value), dtype="<f4").astype(np.float32, copy=True)


def encode_samples(samples: np.ndarray) -> str:
    return base64.b64encode(np.asarray(samples, dtype="<f4").reshape(-1).tobytes()).decode("ascii")


class MoshiBridge:
    def __init__(self, endpoint: str, sample_rate: int, chunk_ms: int) -> None:
        self.endpoint = endpoint
        self.sample_rate = sample_rate
        self.frame_size = round(sample_rate * chunk_ms / 1000)
        self.session: aiohttp.ClientSession | None = None
        self.websocket: aiohttp.ClientWebSocketResponse | None = None
        self.opus_writer: Any = None
        self.opus_reader: Any = None
        self.recv_task: asyncio.Task[Any] | None = None
        self.started = 0.0
        self.session_id: str | None = None
        self.audio: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

    def now(self) -> float:
        return max(0.0, time.monotonic() - self.started)

    async def start(self, sample_id: str, prompt: str | None = None) -> None:
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=30.0))
        self.websocket = await self.session.ws_connect(self.endpoint)
        self.opus_writer = sphn.OpusStreamWriter(self.sample_rate)
        self.opus_reader = sphn.OpusStreamReader(self.sample_rate)
        self.started = time.monotonic()
        self.session_id = f"moshi-{sample_id}-{uuid.uuid4().hex[:8]}"
        self.events.append({"type": "connected", "t": self.now(), "endpoint": self.endpoint})
        if prompt:
            self.events.append(
                {
                    "type": "prompt_unsupported",
                    "t": self.now(),
                    "policy": "record_and_continue",
                }
            )
        self.recv_task = asyncio.create_task(self._receive())
        await asyncio.sleep(0.05)

    async def _receive(self) -> None:
        assert self.websocket is not None
        try:
            async for message in self.websocket:
                event_time = self.now()
                if message.type in {aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED}:
                    self.events.append({"type": "connection_closed", "t": event_time})
                    break
                if message.type == aiohttp.WSMsgType.ERROR:
                    self.events.append({"type": "connection_error", "t": event_time, "error": repr(self.websocket.exception())})
                    break
                if message.type != aiohttp.WSMsgType.BINARY or not message.data:
                    continue
                payload = bytes(message.data)
                kind = payload[0]
                if kind == 0:
                    self.events.append({"type": "handshake", "t": event_time})
                elif kind == 1:
                    pcm = np.asarray(self.opus_reader.append_bytes(payload[1:]), dtype=np.float32).reshape(-1)
                    self.events.append({"type": "audio_packet", "t": event_time, "bytes": len(payload) - 1, "samples": int(pcm.size)})
                    if pcm.size:
                        self.audio.append(
                            {
                                "t": event_time,
                                "sample_rate": self.sample_rate,
                                "pcm_f32": encode_samples(pcm),
                            }
                        )
                elif kind == 2:
                    text = payload[1:].decode("utf-8", errors="replace")
                    self.events.append({"type": "text_token", "t": event_time, "text": text})
                else:
                    self.events.append({"type": "unknown_packet", "t": event_time, "kind": kind, "bytes": len(payload) - 1})
        except Exception as exc:
            self.events.append({"type": "receive_exception", "t": self.now(), "error": repr(exc)})

    async def send_audio(self, samples: np.ndarray, label: str, markers: dict[str, float] | None = None) -> None:
        if self.websocket is None or self.websocket.closed:
            raise ConnectionError("Moshi websocket is not connected")
        segment_start = self.now()
        self.events.append({"type": "input_segment_start", "t": segment_start, "label": label})
        pending_markers = sorted(
            (max(0.0, float(offset)), str(name)) for name, offset in (markers or {}).items()
        )
        marker_index = 0
        frame_count = 0
        for start in range(0, samples.size, self.frame_size):
            frame = samples[start : start + self.frame_size]
            if frame.size < self.frame_size:
                frame = np.pad(frame, (0, self.frame_size - frame.size))
            frame_sent = self.now()
            opus = self.opus_writer.append_pcm(np.asarray(frame, dtype=np.float32))
            if opus:
                await self.websocket.send_bytes(b"\x01" + opus)
            frame_start_s = start / self.sample_rate
            frame_end_s = (start + self.frame_size) / self.sample_rate
            while marker_index < len(pending_markers) and pending_markers[marker_index][0] <= frame_end_s:
                offset_s, marker = pending_markers[marker_index]
                marker_time = frame_sent + min(self.frame_size / self.sample_rate, max(0.0, offset_s - frame_start_s))
                self.events.append(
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
            await asyncio.sleep(self.frame_size / self.sample_rate)
        segment_end = self.now()
        self.events.append(
            {
                "type": "input_segment",
                "t": segment_end,
                "label": label,
                "frames": frame_count,
                "duration_s": frame_count * self.frame_size / self.sample_rate,
                "actual_duration_s": segment_end - segment_start,
            }
        )
        await asyncio.sleep(0)

    async def advance(self, duration_s: float) -> None:
        if duration_s <= 0:
            await asyncio.sleep(0)
            return
        frames = max(1, int(np.ceil(max(0.0, duration_s) * self.sample_rate / self.frame_size)))
        await self.send_audio(np.zeros(frames * self.frame_size, dtype=np.float32), "scheduler_silence")

    async def close(self) -> None:
        if self.websocket is not None and not self.websocket.closed:
            await self.websocket.close()
        if self.recv_task is not None:
            try:
                await asyncio.wait_for(self.recv_task, timeout=2.0)
            except asyncio.TimeoutError:
                self.recv_task.cancel()
        if self.session is not None:
            await self.session.close()
        self.events.append({"type": "session_closed", "t": self.now()})

    def drain(self, **fields: Any) -> dict[str, Any]:
        response = {"ok": True, "worker_time": self.now(), "audio": self.audio, "events": self.events, **fields}
        self.audio = []
        self.events = []
        return response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Native Moshi protocol worker for DuplexLedger.")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--chunk-ms", type=int, default=80)
    return parser.parse_args()


async def main_async() -> int:
    args = parse_args()
    bridge = MoshiBridge(args.endpoint, args.sample_rate, args.chunk_ms)
    while True:
        line = await asyncio.to_thread(sys.stdin.readline)
        if not line:
            break
        try:
            request = json.loads(line)
            command = request.get("command")
            if command == "start":
                await bridge.start(
                    str(request.get("sample_id") or "sample"),
                    str(request["prompt"]) if request.get("prompt") else None,
                )
                response = bridge.drain(session_id=bridge.session_id)
            elif command == "send_audio":
                await bridge.send_audio(
                    decode_samples(str(request["pcm_f32"])),
                    str(request.get("label") or "audio"),
                    request.get("markers"),
                )
                response = bridge.drain()
            elif command == "advance":
                await bridge.advance(float(request.get("duration_s", 0.0)))
                response = bridge.drain()
            elif command == "end_user_event":
                bridge.events.append(
                    {
                        "type": "end_user_event_local",
                        "t": bridge.now(),
                        "semantic_turn_end": bool(request.get("semantic_turn_end")),
                        "response_required": bool(request.get("response_required")),
                    }
                )
                response = bridge.drain(native_marker=False)
            elif command == "health":
                response = bridge.drain(health={"connected": bridge.websocket is not None and not bridge.websocket.closed})
            elif command == "close":
                await bridge.close()
                response = bridge.drain()
            elif command == "shutdown":
                await bridge.close()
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
    raise SystemExit(asyncio.run(main_async()))
