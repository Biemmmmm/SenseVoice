import io
import math
import struct
import wave

import pytest


@pytest.fixture
def wav_bytes():
    def make(*, sample_rate: int = 16_000, duration_seconds: float = 0.05) -> bytes:
        frames = int(sample_rate * duration_seconds)
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            samples = (
                struct.pack("<h", int(10_000 * math.sin(2 * math.pi * 440 * index / sample_rate)))
                for index in range(frames)
            )
            wav.writeframes(b"".join(samples))
        return output.getvalue()

    return make
