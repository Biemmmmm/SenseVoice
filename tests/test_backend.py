import numpy as np
import torch

from sensevoice_service.audio import AudioInput
from sensevoice_service.backend import SenseVoiceBackend
from sensevoice_service.config import Settings


class FakeAutoModel:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    def inference(self, _input, **kwargs):
        self.calls.append(("inference", kwargs))
        return [{"key": "upstream-short", "text": "<|zh|>短音频"}]

    def generate(self, **kwargs):
        self.calls.append(("generate", kwargs))
        return [{"key": "upstream-long", "text": "<|zh|>长音频"}]


def _audio(name: str, duration_seconds: float) -> AudioInput:
    return AudioInput(
        name=name,
        samples=np.zeros(160, dtype=np.float32),
        duration_seconds=duration_seconds,
        source_sample_rate=16_000,
    )


def test_backend_routes_short_audio_directly_and_long_audio_through_vad() -> None:
    backend = SenseVoiceBackend(Settings(short_audio_seconds=30))
    fake_model = FakeAutoModel()
    backend._model = fake_model
    backend._torch = torch
    backend._postprocess = lambda text: text

    result = backend.transcribe([_audio("short", 5), _audio("long", 31)], "zh", True)

    assert [call[0] for call in fake_model.calls] == ["inference", "generate"]
    assert fake_model.calls[0][1]["key"] == ["short"]
    assert "key" not in fake_model.calls[1][1]
    assert fake_model.calls[1][1]["merge_vad"] is True
    assert [item["key"] for item in result] == ["short", "long"]
    assert [item["clean_text"] for item in result] == ["短音频", "长音频"]
