from __future__ import annotations

from pathlib import Path

from adapters.common.realtime import WorkerBackedAdapter


class PersonaPlexFullDuplexAdapter(WorkerBackedAdapter):
    model_id = "personaplex"

    def _worker_script(self) -> Path:
        return Path(__file__).with_name("native_worker.py")

    def _prompt(self) -> str | None:
        if self.language == "chinese":
            return "你是一个语音助手。"
        return "You are a voice assistant."

    def _worker_command(self) -> list[str]:
        command = super()._worker_command()
        command.extend(
            [
                "--voice-prompt",
                str(self.profile["voice_prompt"]),
                "--seed",
                str(self.protocol_config.get("random_seed", 20260807)),
            ]
        )
        return command

    def _cancel_assistant_response(self) -> bool:
        # PersonaPlex does not expose an explicit turn-end message.  The
        # benchmark may nevertheless need to stop an overlong response before
        # the next same-session memory question.  The native worker forwards a
        # protocol cancellation to the local websocket server; the server
        # mutes/discards generated media without resetting the LM/KV state.
        response = self._request({"command": "cancel_response"}, timeout_s=40.0)
        return bool(response.get("cancelled"))
