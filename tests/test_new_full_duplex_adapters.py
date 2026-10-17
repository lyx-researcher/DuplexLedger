from __future__ import annotations

from pathlib import Path

import yaml

from adapters.lychee_fd import LycheeFDFullDuplexAdapter
from adapters.minicpmo45 import MiniCPMO45FullDuplexAdapter
from adapters.personaplex import PersonaPlexFullDuplexAdapter


ROOT = Path(__file__).resolve().parents[1]


def make_adapter(adapter_type, model_name: str, tmp_path: Path):
    profiles = yaml.safe_load((ROOT / "configs" / "model_profiles.yaml").read_text(encoding="utf-8"))["models"]
    return adapter_type(
        project_root=ROOT,
        output_dir=tmp_path / model_name,
        profile=profiles[model_name],
        protocol_config={"random_seed": 20260807},
        vad_config={
            "sample_rate": 16000,
            "chunk_size": 320,
            "min_speech_ms": 100,
            "min_silence_ms": 200,
        },
        language="english",
    )


def test_personaplex_worker_command_carries_native_voice_prompt(tmp_path: Path) -> None:
    adapter = make_adapter(PersonaPlexFullDuplexAdapter, "personaplex", tmp_path)
    command = adapter._worker_command()
    assert command[0].endswith("/personaplex_duplex/bin/python")
    assert command[command.index("--voice-prompt") + 1] == "NATF2.pt"
    assert command[command.index("--seed") + 1] == "20260807"
    assert command[command.index("--endpoint") + 1].startswith("wss://")


def test_minicpmo_worker_command_freezes_native_clock_and_seed(tmp_path: Path) -> None:
    adapter = make_adapter(MiniCPMO45FullDuplexAdapter, "minicpmo45", tmp_path)
    command = adapter._worker_command()
    assert command[command.index("--native-window-ms") + 1] == "1000"
    assert command[command.index("--seed") + 1] == "20260807"
    assert command[command.index("--sliding-window-mode") + 1] == "off"


def test_lychee_worker_command_uses_official_realtime_endpoint(tmp_path: Path) -> None:
    adapter = make_adapter(LycheeFDFullDuplexAdapter, "lychee_fd", tmp_path)
    command = adapter._worker_command()
    assert command[command.index("--endpoint") + 1] == "http://127.0.0.1:7860"
    assert command[command.index("--infer-window-ms") + 1] == "400"
    assert command[command.index("--prompt-voice") + 1] == "default_male"
    profile = yaml.safe_load((ROOT / "configs" / "model_profiles.yaml").read_text(encoding="utf-8"))["models"]["lychee_fd"]
    assert "LYCHEEFD_BACKEND=hf" in profile["launch"]["command"]
    assert profile["inference_backend"] == "hf_realtime"


def test_new_profiles_satisfy_duplexledger_capability_contract() -> None:
    profiles = yaml.safe_load((ROOT / "configs" / "model_profiles.yaml").read_text(encoding="utf-8"))["models"]
    required = {
        "streaming_audio_input",
        "streaming_audio_output",
        "simultaneous_send_receive",
        "persistent_session",
        "same_session_audio_qa",
        "interruption_support",
        "backchannel_support",
        "assistant_audio_capture",
        "raw_event_capture",
        "server_health_check",
    }
    for model_name in ("personaplex", "minicpmo45", "lychee_fd"):
        capabilities = profiles[model_name]["capabilities"]
        assert all(capabilities[name] is True for name in required)
