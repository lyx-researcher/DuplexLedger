from __future__ import annotations

import base64
import json
import select
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np


def encode_float32(samples: np.ndarray) -> str:
    array = np.asarray(samples, dtype="<f4").reshape(-1)
    return base64.b64encode(array.tobytes()).decode("ascii")


def decode_float32(value: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(value), dtype="<f4").astype(np.float32, copy=True)


class JsonLineWorker:
    def __init__(self, command: list[str], stderr_path: Path, timeout_s: float) -> None:
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_handle = stderr_path.open("ab")
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_handle,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.timeout_s = timeout_s

    @property
    def pid(self) -> int:
        return self._process.pid

    def request(self, payload: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
        if self._process.poll() is not None:
            raise RuntimeError(f"Native adapter worker exited with code {self._process.returncode}")
        if self._process.stdin is None or self._process.stdout is None:
            raise RuntimeError("Native adapter worker pipes are unavailable")
        self._process.stdin.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._process.stdin.flush()
        deadline = time.monotonic() + (timeout_s if timeout_s is not None else self.timeout_s)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Native adapter worker timed out for command {payload.get('command')}")
            ready, _, _ = select.select([self._process.stdout], [], [], remaining)
            if not ready:
                continue
            line = self._process.stdout.readline()
            if not line:
                raise RuntimeError(f"Native adapter worker closed stdout with code {self._process.poll()}")
            response = json.loads(line)
            if not isinstance(response, dict):
                raise RuntimeError("Native adapter worker returned a non-object response")
            if not response.get("ok", False):
                raise RuntimeError(str(response.get("error") or "Native adapter worker command failed"))
            return response

    def close(self) -> None:
        if self._process.poll() is None:
            try:
                self.request({"command": "shutdown"}, timeout_s=10.0)
            except Exception:
                self._process.terminate()
            try:
                self._process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=5.0)
        self._stderr_handle.close()
