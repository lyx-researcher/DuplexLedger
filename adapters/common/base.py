from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class AdapterCapabilities:
    streaming_audio_input: bool
    streaming_audio_output: bool
    simultaneous_send_receive: bool
    persistent_session: bool
    same_session_audio_qa: bool
    interruption_support: bool
    backchannel_support: bool
    assistant_audio_capture: bool
    raw_event_capture: bool
    explicit_user_event_end: bool
    server_health_check: bool

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


@dataclass
class AdapterEvent:
    event_type: str
    wall_time: float
    media_time: float
    duration: float = 0.0
    text: str = ""
    speech: bool = False
    question_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FullDuplexAdapter(ABC):
    model_id: str
    sample_rate: int
    capabilities: AdapterCapabilities

    @abstractmethod
    def start_session(self, sample_id: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def send_audio_event(self, *, duration_s: float, stage: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def end_user_event(self, *, semantic_turn_end: bool, response_required: bool, stage: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def wait_for_state(self, *, target_state: str, min_active_speech_s: float, timeout_s: float) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def wait(self, duration_s: float) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def answer_question(self, question: dict[str, Any], *, input_duration_s: float, start_timeout_s: float, answer_timeout_s: float) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def is_assistant_speaking(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def close_session(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def events(self) -> list[AdapterEvent]:
        raise NotImplementedError

    @property
    @abstractmethod
    def wall_time(self) -> float:
        raise NotImplementedError

    @property
    @abstractmethod
    def media_time(self) -> float:
        raise NotImplementedError
