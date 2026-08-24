import numpy as np
import pytest

from sensevoice_service.audio import TARGET_SAMPLE_RATE, decode_audio, get_resample_plan
from sensevoice_service.config import Settings
from sensevoice_service.errors import ServiceError


def test_decode_resamples_and_uses_cached_plan(wav_bytes) -> None:
    get_resample_plan.cache_clear()
    data = wav_bytes(sample_rate=8_000, duration_seconds=0.1)

    first = decode_audio(data, "first.wav", Settings())
    second = decode_audio(data, "second.wav", Settings())

    assert first.samples.dtype == np.float32
    assert len(first.samples) == TARGET_SAMPLE_RATE // 10
    assert second.source_sample_rate == 8_000
    assert get_resample_plan.cache_info().hits == 1


def test_decode_rejects_audio_over_duration_limit(wav_bytes) -> None:
    settings = Settings(max_audio_seconds=0.01, short_audio_seconds=0.01)

    with pytest.raises(ServiceError) as error:
        decode_audio(wav_bytes(duration_seconds=0.02), "long.wav", settings)

    assert error.value.status_code == 413
    assert error.value.code == "audio_too_long"
