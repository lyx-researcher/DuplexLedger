from __future__ import annotations

from pathlib import Path

from adapters.common.realtime import WorkerBackedAdapter


class MiniCPMO45FullDuplexAdapter(WorkerBackedAdapter):
    model_id = "minicpmo45"

    def _worker_script(self) -> Path:
        return Path(__file__).with_name("native_worker.py")

    def _worker_command(self) -> list[str]:
        python = str(self.profile["environment"]["python"])
        command = [
            python,
            str(self._worker_script()),
            "--model-path",
            str(self.profile["checkpoint_path"]),
            "--ref-audio",
            str(self.profile["ref_audio_path"]),
            "--sample-rate",
            str(self.sample_rate),
            "--chunk-ms",
            str(self.chunk_ms),
            "--native-window-ms",
            str(self.profile.get("native_window_ms", 1000)),
            "--seed",
            str(self.protocol_config.get("random_seed", 20260807)),
        ]
        if self.profile.get("sliding_window_mode"):
            command.extend(["--sliding-window-mode", str(self.profile["sliding_window_mode"])])
        return command

    def _cancel_assistant_response(self) -> bool:
        response = self._request({"command": "cancel_response"}, timeout_s=40.0)
        return bool(response.get("cancelled"))
