#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import ssl
import sys
import time
import traceback
import uuid
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import aiohttp
import numpy as np
import sphn


PROTOCOL_STDOUT = sys.stdout
sys.stdout = sys.stderr


def decode_samples(value: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(value), dtype="<f4").astype(np.float32, copy=True)


def encode_samples(samples: np.ndarray) -> str:
    return base64.b64encode(np.asarray(samples, dtype="<f4").reshape(-1).tobytes()).decode("ascii")


def endpoint_with_prompts(endpoint: str, voice_prompt: str, text_prompt: str | None, seed: int) -> str:
    parts = urlsplit(endpoint)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query.update({"voice_prompt": voice_prompt, "text_prompt": text_prompt or "", "seed": str(seed)})
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


class PersonaPlexBridge:
    def __init__(self, endpoint: str, sample_rate: int, chunk_ms: int, voice_prompt: str, seed: int) -> None:
        self.endpoint = endpoint
        self.sample_rate = sample_rate
        self.frame_size = round(sample_rate * chunk_ms / 1000)
        self.voice_prompt = voice_prompt
        self.seed = seed
        self.session: aiohttp.ClientSession | None = None
        self.websocket: aiohttp.ClientWebSocketResponse | None = None
        self.opus_writer: Any = None
        self.opus_reader: Any = None
        self.recv_task: asyncio.Task[Any] | None = None
        self.handshake_event: asyncio.Event | None = None
        self.started = 0.0
        self.session_id: str | None = None
        self.audio: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.output_muted = False
        self._control_waiters: dict[int, asyncio.Event] = {}

    def now(self) -> float:
        return max(0.0, time.monotonic() - self.started)

    async def start(self, sample_id: str, prompt: str | None = None) -> None:
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=30.0))
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
        endpoint = endpoint_with_prompts(self.endpoint, self.voice_prompt, prompt, self.seed)
        self.websocket = await self.session.ws_connect(endpoint, ssl=ssl_context)
        self.opus_writer = sphn.OpusStreamWriter(self.sample_rate)
        self.opus_reader = sphn.OpusStreamReader(self.sample_rate)
        self.handshake_event = asyncio.Event()
        self.output_muted = False
        self._control_waiters.clear()
        self.started = time.monotonic()
        self.session_id = f"personaplex-{sample_id}-{uuid.uuid4().hex[:8]}"
        self.events.append(
            {
                "type": "connected",
                "t": self.now(),
                "endpoint": self.endpoint,
                "voice_prompt": self.voice_prompt,
                "seed": self.seed,
                "text_prompt_supplied": bool(prompt),
                "tls_verification": "disabled_for_local_self_signed_server",
            }
        )
        self.recv_task = asyncio.create_task(self._receive())
        try:
            await asyncio.wait_for(self.handshake_event.wait(), timeout=60.0)
        except asyncio.TimeoutError as exc:
            raise TimeoutError("PersonaPlex did not complete its native handshake within 60 seconds") from exc

    async def _receive(self) -> None:
        assert self.websocket is not None
        try:
            async for message in self.websocket:
                event_time = self.now()
                if message.type in {aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED}:
                    self.events.append({"type": "connection_closed", "t": event_time})
                    break
                if message.type == aiohttp.WSMsgType.ERROR:
                    self.events.append(
                        {"type": "connection_error", "t": event_time, "error": repr(self.websocket.exception())}
                    )
                    break
                if message.type != aiohttp.WSMsgType.BINARY or not message.data:
                    continue
                payload = bytes(message.data)
                kind = payload[0]
                if kind == 0:
                    self.events.append({"type": "handshake", "t": event_time})
                    if self.handshake_event is not None:
                        self.handshake_event.set()
                elif kind == 1:
                    self.opus_reader.append_bytes(payload[1:])
                    decoded = self.opus_reader.read_pcm()
                    pcm = np.asarray(decoded, dtype=np.float32).reshape(-1) if decoded is not None else np.empty(0, dtype=np.float32)
                    self.events.append(
                        {"type": "audio_packet", "t": event_time, "bytes": len(payload) - 1, "samples": int(pcm.size)}
                    )
                    if pcm.size:
                        self.audio.append(
                            {"t": event_time, "sample_rate": self.sample_rate, "pcm_f32": encode_samples(pcm)}
                        )
                elif kind == 2:
                    self.events.append(
                        {"type": "text_token", "t": event_time, "text": payload[1:].decode("utf-8", errors="replace")}
                    )
                elif kind in (3, 4):
                    # Local PersonaPlex server control acknowledgement.  Kind
                    # 3 mutes the currently generated response and kind 4
                    # resumes output for the next real user segment.  The
                    # model session itself remains alive, so its KV/memory
                    # state is preserved across cancellation.
                    # ``payload`` includes the one-byte packet kind.  The
                    # server's acknowledgement flag is therefore payload[1],
                    # not payload[0] (which is always 3/4 here).
                    ack_payload = payload[1:]
                    acknowledged = not ack_payload or ack_payload[0] == 1
                    if kind == 3:
                        if acknowledged:
                            self.output_muted = True
                        event_type = "stop_tts"
                        reason = "protocol_cancel_response"
                    else:
                        if acknowledged:
                            self.output_muted = False
                        event_type = "resume_tts"
                        reason = "protocol_resume_response"
                    self.events.append(
                        {
                            "type": event_type,
                            "t": event_time,
                            "reason": reason,
                            "acknowledged": acknowledged,
                        }
                    )
                    waiter = self._control_waiters.get(kind)
                    if waiter is not None:
                        waiter.set()
                else:
                    self.events.append(
                        {"type": "unknown_packet", "t": event_time, "kind": kind, "bytes": len(payload) - 1}
                    )
        except Exception as exc:
            self.events.append({"type": "receive_exception", "t": self.now(), "error": repr(exc)})

    async def _control(self, kind: int, event_name: str) -> bool:
        if self.websocket is None or self.websocket.closed:
            return False
        if kind not in (3, 4):
            raise ValueError(f"Unsupported PersonaPlex control kind: {kind}")
        waiter = asyncio.Event()
        self._control_waiters[kind] = waiter
        try:
            await self.websocket.send_bytes(bytes((kind,)))
            try:
                await asyncio.wait_for(waiter.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                self.events.append(
                    {"type": f"{event_name}_timeout", "t": self.now(), "acknowledged": False}
                )
                return False
            # The receive loop records the server's acknowledgement on the
            # event and stores the resulting mute state.  A control packet
            # reaching the socket is not sufficient if the server rejected
            # it, so inspect the state for cancellation/resume explicitly.
            return bool(self.output_muted) if kind == 3 else not bool(self.output_muted)
        finally:
            self._control_waiters.pop(kind, None)

    async def cancel_response(self) -> bool:
        return await self._control(3, "cancel_response")

    async def resume_response(self) -> bool:
        return await self._control(4, "resume_response")

    async def send_audio(self, samples: np.ndarray, label: str, markers: dict[str, float] | None = None) -> None:
        if self.websocket is None or self.websocket.closed:
            raise ConnectionError("PersonaPlex websocket is not connected")
        # Scheduler silence is used to wait for quiet after cancellation and
        # must remain muted.  The first actual user segment resumes output,
        # while retaining the same websocket/model session.
        if self.output_muted and label != "scheduler_silence":
            if not await self.resume_response():
                raise ConnectionError("PersonaPlex server did not acknowledge output resume")
        segment_start = self.now()
        self.events.append({"type": "input_segment_start", "t": segment_start, "label": label})
        pending_markers = sorted((max(0.0, float(offset)), str(name)) for name, offset in (markers or {}).items())
        marker_index = 0
        frame_count = 0
        for start in range(0, samples.size, self.frame_size):
            frame = samples[start : start + self.frame_size]
            if frame.size < self.frame_size:
                frame = np.pad(frame, (0, self.frame_size - frame.size))
            frame_sent = self.now()
            self.opus_writer.append_pcm(np.asarray(frame, dtype=np.float32))
            opus = self.opus_writer.read_bytes()
            if opus:
                await self.websocket.send_bytes(b"\x01" + opus)
            frame_start_s = start / self.sample_rate
            frame_end_s = (start + self.frame_size) / self.sample_rate
            while marker_index < len(pending_markers) and pending_markers[marker_index][0] <= frame_end_s:
                offset_s, marker = pending_markers[marker_index]
                self.events.append(
                    {
                        "type": "input_marker",
                        "t": frame_sent + min(self.frame_size / self.sample_rate, max(0.0, offset_s - frame_start_s)),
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
        frames = max(1, int(np.ceil(duration_s * self.sample_rate / self.frame_size)))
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
    parser = argparse.ArgumentParser(description="Native PersonaPlex protocol worker for DuplexLedger.")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--chunk-ms", type=int, default=80)
    parser.add_argument("--voice-prompt", required=True)
    parser.add_argument("--seed", required=True, type=int)
    return parser.parse_args()


async def main_async() -> int:
    args = parse_args()
    bridge = PersonaPlexBridge(args.endpoint, args.sample_rate, args.chunk_ms, args.voice_prompt, args.seed)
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
            elif command == "cancel_response":
                cancelled = await bridge.cancel_response()
                response = bridge.drain(cancelled=cancelled)
            elif command == "resume_response":
                resumed = await bridge.resume_response()
                response = bridge.drain(resumed=resumed)
            elif command == "health":
                response = bridge.drain(
                    health={"connected": bridge.websocket is not None and not bridge.websocket.closed}
                )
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
