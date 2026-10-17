from __future__ import annotations

from pathlib import Path

from adapters.common.realtime import WorkerBackedAdapter


class FreezeOmniFullDuplexAdapter(WorkerBackedAdapter):
    model_id = "freeze_omni"

    def _worker_script(self) -> Path:
        return Path(__file__).with_name("native_worker.py")

    def _cancel_assistant_response(self) -> bool:
        response = self._request({"command": "cancel_response"}, timeout_s=40.0)
        return bool(response.get("cancelled"))
