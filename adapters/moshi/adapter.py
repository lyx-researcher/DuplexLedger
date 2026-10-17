from __future__ import annotations

from pathlib import Path

from adapters.common.realtime import WorkerBackedAdapter


class MoshiFullDuplexAdapter(WorkerBackedAdapter):
    model_id = "moshi"

    def _worker_script(self) -> Path:
        return Path(__file__).with_name("native_worker.py")
