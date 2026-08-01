import io
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from sensevoice_service.app import create_app
from sensevoice_service.config import Settings

pytestmark = pytest.mark.model

SAMPLE = Path(__file__).parents[1] / "runtime" / "llama.cpp" / "tests" / "sample.wav"


def _model_tests_enabled() -> bool:
    return os.getenv("SENSEVOICE_RUN_MODEL_TESTS") == "1"


def _long_wav() -> bytes:
    samples, sample_rate = sf.read(SAMPLE, dtype="float32")
    output = io.BytesIO()
    sf.write(output, np.tile(samples, 6), sample_rate, format="WAV", subtype="PCM_16")
    return output.getvalue()


@pytest.mark.skipif(not _model_tests_enabled(), reason="set SENSEVOICE_RUN_MODEL_TESTS=1 for cached model tests")
def test_real_model_ready_short_golden_and_long_vad() -> None:
    settings = Settings(offline=True, max_audio_seconds=120)
    app = create_app(settings)

    with TestClient(app) as client:
        ready = client.get("/ready")
        short = client.post(
            "/api/v1/asr",
            files={"files": ("sample.wav", SAMPLE.read_bytes(), "audio/wav")},
            data={"keys": "short-golden", "lang": "zh", "use_itn": "true"},
        )
        long = client.post(
            "/api/v1/asr",
            files={"files": ("long.wav", _long_wav(), "audio/wav")},
            data={"keys": "long-vad", "lang": "zh", "use_itn": "true"},
        )

    assert ready.status_code == 200
    assert short.status_code == 200
    assert short.json()["result"][0]["key"] == "short-golden"
    assert short.json()["result"][0]["text"].rstrip("。") == "我想问我在滨海新区有房"
    assert long.status_code == 200
    assert long.json()["result"][0]["key"] == "long-vad"
    assert "我想问我在滨海新区有房" in long.json()["result"][0]["text"]
    assert long.json()["meta"]["inference_ms"] > short.json()["meta"]["inference_ms"]
