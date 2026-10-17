#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import random
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
from transformers import AutoModel


PROTOCOL_STDOUT = sys.stdout
sys.stdout = sys.stderr


def decode_samples(value: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(value), dtype="<f4").astype(np.float32, copy=True)


def encode_samples(samples: np.ndarray) -> str:
    return base64.b64encode(np.asarray(samples, dtype="<f4").reshape(-1).tobytes()).decode("ascii")


class MiniCPMO45Bridge:
    def __init__(
        self,
        model_path: Path,
        ref_audio_path: Path,
        sample_rate: int,
        chunk_ms: int,
        native_window_ms: int,
        seed: int,
        sliding_window_mode: str,
    ) -> None:
        self.model_path = model_path
        self.ref_audio_path = ref_audio_path
        self.sample_rate = sample_rate
        self.transport_frame_samples = round(sample_rate * chunk_ms / 1000)
        self.native_window_samples = round(sample_rate * native_window_ms / 1000)
        self.native_window_ms = native_window_ms
        self.seed = seed
        self.sliding_window_mode = sliding_window_mode
        self.started = 0.0
        self.session_id: str | None = None
        self.audio: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.output_lock = threading.Lock()
        self.input_buffer = np.zeros(0, dtype=np.float32)
        self.was_speaking = False
        self.native_unit_index = 0
        self._unit_queue: list[tuple[int, np.ndarray, int]] = []
        self._active_units = 0
        self._unit_condition = threading.Condition()
        self._stop_worker = False
        self._response_generation = 0
        self.memory_context = ""
        self.memory_context_status = "not_set"
        self.memory_context_pending = False
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="minicpm-native-inference",
            daemon=True,
        )
        self._inference_thread.start()

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.base_model = AutoModel.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            attn_implementation="sdpa",
            torch_dtype=torch.bfloat16,
            init_vision=False,
            init_audio=True,
            init_tts=True,
            local_files_only=True,
        )
        self.base_model.eval().cuda()
        self.model = self.base_model.as_duplex(sliding_window_mode=sliding_window_mode)
        self.ref_audio, _ = librosa.load(str(ref_audio_path), sr=sample_rate, mono=True)

    def now(self) -> float:
        return max(0.0, time.monotonic() - self.started)

    def start(self, sample_id: str, prompt: str | None) -> None:
        self.started = time.monotonic()
        self.session_id = f"minicpmo45-{sample_id}-{uuid.uuid4().hex[:8]}"
        full_prompt = self.model.prepare(
            prefix_system_prompt=prompt or "You are a voice assistant.",
            ref_audio=self.ref_audio,
            prompt_wav_path=str(self.ref_audio_path),
        )
        self.input_buffer = np.zeros(0, dtype=np.float32)
        self.memory_context = ""
        self.memory_context_status = "not_set"
        self.memory_context_pending = False
        self.was_speaking = False
        self.native_unit_index = 0
        with self._unit_condition:
            self._unit_queue.clear()
            self._response_generation += 1
        self._append_event(
            {
                "type": "model_session_prepared",
                "t": self.now(),
                "model_path": str(self.model_path),
                "ref_audio_path": str(self.ref_audio_path),
                "native_window_ms": self.native_window_ms,
                "decode_mode": "greedy",
                "sliding_window_mode": self.sliding_window_mode,
                "prompt_transport": "model.prepare.prefix_system_prompt",
                "prepared_prompt_length": len(full_prompt or ""),
                "input_execution": "realtime_ingress_background_native_inference",
            }
        )

    def _append_event(self, event: dict[str, Any]) -> None:
        with self.output_lock:
            self.events.append(event)

    def _inference_loop(self) -> None:
        while True:
            with self._unit_condition:
                while not self._unit_queue and not self._stop_worker:
                    self._unit_condition.wait(timeout=0.1)
                if not self._unit_queue and self._stop_worker:
                    return
                unit_index, unit, generation = self._unit_queue.pop(0)
                self._active_units += 1
            try:
                self._run_native_unit(unit, unit_index, generation)
            except Exception as exc:
                self._append_event(
                    {
                        "type": "native_unit_error",
                        "t": self.now(),
                        "unit_index": unit_index,
                        "error": repr(exc),
                    }
                )
            finally:
                with self._unit_condition:
                    self._active_units = max(0, self._active_units - 1)
                    self._unit_condition.notify_all()

    def _wait_for_idle(self, timeout_s: float = 120.0) -> bool:
        deadline = time.monotonic() + timeout_s
        with self._unit_condition:
            while self._unit_queue or self._active_units:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._unit_condition.wait(timeout=remaining)
        return True

    def _run_native_unit(self, unit: np.ndarray, unit_index: int, generation: int) -> None:
        unit_started = self.now()
        # Feed the audio unit first, then append the ACT-Mem text as a native
        # text-only prefill unit.  The latter sets pending_logits from the
        # final memory token, so the following generation is conditioned on
        # memory while preserving the persistent KV state.
        prefill = self.model.streaming_prefill(audio_waveform=unit, frame_list=[])
        if not bool(prefill.get("success")):
            raise RuntimeError(f"MiniCPM-o duplex prefill failed: {prefill.get('reason')}")
        if self.memory_context_pending and self.memory_context:
            memory_prefill = self.model.streaming_prefill(
                text_list=[
                    "Use the following verified memory to answer the next user question.\n"
                    + self.memory_context
                ]
            )
            if not bool(memory_prefill.get("success")):
                raise RuntimeError(f"MiniCPM-o ACT-Mem text prefill failed: {memory_prefill.get('reason')}")
            self._append_event({
                "type": "actmem_memory_text_fed",
                "t": self.now(),
                "conditioning_path": "streaming_prefill(text_list)",
                "n_chars": len(self.memory_context),
            })
            self.memory_context_pending = False
        result = self.model.streaming_generate(
            prompt_wav_path=str(self.ref_audio_path),
            max_new_speak_tokens_per_chunk=20,
            decode_mode="greedy",
        )
        event_time = self.now()
        is_listen = bool(result.get("is_listen", True))
        text = str(result.get("text") or "")
        with self._unit_condition:
            cancelled = generation != self._response_generation
        if cancelled:
            self.model.clear_session_stop()
            self.model.clear_break_event()
            self._append_event(
                {
                    "type": "duplex_unit_discarded",
                    "t": event_time,
                    "unit_index": unit_index,
                    "reason": "response_cancelled_during_inference",
                    "native_unit_wall_s": event_time - unit_started,
                }
            )
            return
        self._append_event(
            {
                "type": "duplex_unit",
                "t": event_time,
                "unit_index": unit_index,
                "is_listen": is_listen,
                "end_of_turn": bool(result.get("end_of_turn")),
                "text": text,
                "model_current_time": result.get("current_time"),
                "prefill_cost_s": prefill.get("cost_all"),
                "generation_cost_s": result.get("cost_all"),
                "native_unit_wall_s": event_time - unit_started,
                "n_tokens": result.get("n_tokens"),
                "n_tts_tokens": result.get("n_tts_tokens"),
            }
        )
        if is_listen and self.was_speaking:
            self._append_event({"type": "stop_tts", "t": event_time, "reason": "model_listen_state"})
        waveform = result.get("audio_waveform")
        if waveform is not None:
            waveform_np = np.asarray(waveform, dtype=np.float32).reshape(-1)
            if waveform_np.size and float(np.max(np.abs(waveform_np))) > 1e-6:
                with self.output_lock:
                    self.audio.append(
                        {
                            "t": event_time,
                            "sample_rate": 24000,
                            "pcm_f32": encode_samples(waveform_np),
                        }
                    )
        self.was_speaking = not is_listen

    def _accept_frame(self, frame: np.ndarray) -> None:
        self.input_buffer = np.concatenate((self.input_buffer, np.asarray(frame, dtype=np.float32)))
        while self.input_buffer.size >= self.native_window_samples:
            unit = self.input_buffer[: self.native_window_samples].copy()
            self.input_buffer = self.input_buffer[self.native_window_samples :].copy()
            with self._unit_condition:
                unit_index = self.native_unit_index
                self.native_unit_index += 1
                self._unit_queue.append((unit_index, unit, self._response_generation))
                self._unit_condition.notify()

    def send_audio(self, samples: np.ndarray, label: str, markers: dict[str, float] | None = None) -> None:
        segment_start = self.now()
        self._append_event({"type": "input_segment_start", "t": segment_start, "label": label})
        pending_markers = sorted((max(0.0, float(offset)), str(name)) for name, offset in (markers or {}).items())
        marker_index = 0
        frame_count = 0
        for start in range(0, samples.size, self.transport_frame_samples):
            frame = samples[start : start + self.transport_frame_samples]
            original_size = int(frame.size)
            frame_sent = self.now()
            if frame.size:
                self._accept_frame(frame)
            frame_start_s = start / self.sample_rate
            frame_end_s = (start + original_size) / self.sample_rate
            while marker_index < len(pending_markers) and pending_markers[marker_index][0] <= frame_end_s:
                offset_s, marker = pending_markers[marker_index]
                self._append_event(
                    {
                        "type": "input_marker",
                        "t": frame_sent + min(original_size / self.sample_rate, max(0.0, offset_s - frame_start_s)),
                        "label": label,
                        "marker": marker,
                        "offset_s": offset_s,
                    }
                )
                marker_index += 1
            frame_count += 1
            target = segment_start + min(samples.size, start + original_size) / self.sample_rate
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
                "native_buffered_samples": int(self.input_buffer.size),
                "pending_native_units": self._pending_native_units(),
            }
        )

    def _pending_native_units(self) -> int:
        with self._unit_condition:
            return len(self._unit_queue) + self._active_units

    def advance(self, duration_s: float) -> None:
        if duration_s <= 0:
            return
        sample_count = max(1, round(duration_s * self.sample_rate))
        self.send_audio(np.zeros(sample_count, dtype=np.float32), "scheduler_silence")

    def cancel_response(self) -> bool:
        with self._unit_condition:
            self._response_generation += 1
            self._unit_queue.clear()
        self.model.set_session_stop()
        self.model.current_turn_ended = True
        self.model.tts_text_start_pos = 0
        self.model.tts_past_key_values = None
        self.model.tts_current_turn_start_time = None
        self.model._reset_token2wav_for_new_turn()
        self._append_event({"type": "stop_tts", "t": self.now(), "reason": "protocol_cancel_response"})
        self._append_event(
            {
                "type": "native_response_state_cancelled",
                "t": self.now(),
                "session_reset": False,
                "decoder_cache_preserved": True,
            }
        )
        self.was_speaking = False
        return True

    def set_memory_context(self, serialized_memory: str, question_id: str = "") -> dict[str, Any]:
        """Install a QA-scoped memory condition without resetting duplex state.

        MiniCPM-o releases differ in their optional conditioning API.  We use
        it when exposed by the native object and otherwise retain the context
        for tracing; callers can then report an unsupported white-box hook
        instead of silently claiming that memory was injected.
        """
        self.memory_context = str(serialized_memory or "")
        # The released MiniCPMODuplex class has no set_memory_context method,
        # but its streaming_prefill(text_list=...) path is a native text
        # conditioning interface.  The context is consumed by the next audio
        # unit without resetting KV state.
        self.memory_context_pending = bool(self.memory_context)
        self.memory_context_status = "native_streaming_prefill_text_list" if self.memory_context else "empty"
        self._append_event({
            "type": "actmem_memory_context",
            "t": self.now(),
            "question_id": question_id,
            "status": self.memory_context_status,
            "n_chars": len(self.memory_context),
        })
        return {"ok": True, "memory_context_status": self.memory_context_status}

    def close(self) -> None:
        with self._unit_condition:
            self._stop_worker = True
            self._unit_queue.clear()
            self._unit_condition.notify_all()
        self._inference_thread.join(timeout=30.0)
        self.model.set_session_stop()
        self._append_event(
            {
                "type": "session_closed",
                "t": self.now(),
                "unconsumed_native_buffer_samples": int(self.input_buffer.size),
            }
        )

    def drain(self, **fields: Any) -> dict[str, Any]:
        with self.output_lock:
            audio = self.audio
            events = self.events
            self.audio = []
            self.events = []
        with self._unit_condition:
            pending_units = len(self._unit_queue) + self._active_units
        response = {
            "ok": True,
            "worker_time": self.now(),
            "audio": audio,
            "events": events,
            "pending_native_units": pending_units,
            **fields,
        }
        return response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Native MiniCPM-o 4.5 duplex worker for DuplexLedger.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--ref-audio", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--chunk-ms", type=int, default=80)
    parser.add_argument("--native-window-ms", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--sliding-window-mode", choices=("off", "basic", "context"), default="off")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model_path.is_dir():
        raise FileNotFoundError(args.model_path)
    if not args.ref_audio.is_file():
        raise FileNotFoundError(args.ref_audio)
    bridge = MiniCPMO45Bridge(
        args.model_path,
        args.ref_audio,
        args.sample_rate,
        args.chunk_ms,
        args.native_window_ms,
        args.seed,
        args.sliding_window_mode,
    )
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
                idle = bridge._wait_for_idle(timeout_s=120.0)
                if not idle:
                    raise TimeoutError("MiniCPM-o native inference backlog did not drain before turn boundary")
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
            elif command == "set_memory_context":
                response = bridge.drain(**bridge.set_memory_context(
                    str(request.get("serialized_memory") or ""),
                    str(request.get("question_id") or ""),
                ))
            elif command == "health":
                response = bridge.drain(
                    health={"loaded": True, "device": str(next(bridge.base_model.parameters()).device)}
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
