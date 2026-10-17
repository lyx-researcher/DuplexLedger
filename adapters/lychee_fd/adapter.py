from __future__ import annotations

from pathlib import Path

from adapters.common.realtime import WorkerBackedAdapter


class LycheeFDFullDuplexAdapter(WorkerBackedAdapter):
    model_id = "lychee_fd"

    def _worker_script(self) -> Path:
        return Path(__file__).with_name("native_worker.py")

    def _worker_command(self) -> list[str]:
        command = super()._worker_command()
        command.extend(
            [
                "--infer-window-ms",
                str(self.profile.get("native_infer_window_ms", 400)),
                "--prompt-voice",
                str(self.profile.get("prompt_voice", "male")),
            ]
        )
        return command

    def _cancel_assistant_response(self) -> bool:
        response = self._request({"command": "cancel_response"}, timeout_s=40.0)
        return bool(response.get("cancelled"))
