import math
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO

import numpy as np
import soundfile as sf
from fastapi import UploadFile
from scipy.signal import firwin, resample_poly

from .config import Settings
from .errors import ServiceError

TARGET_SAMPLE_RATE = 16_000
MAX_CHANNELS = 8
MIN_SAMPLE_RATE = 8_000
MAX_SAMPLE_RATE = 192_000


@dataclass(frozen=True, slots=True)
class AudioInput:
    name: str
    samples: np.ndarray
    duration_seconds: float
    source_sample_rate: int


@dataclass(frozen=True, slots=True)
class ResamplePlan:
    up: int
    down: int
    window: np.ndarray


@lru_cache(maxsize=32)
def get_resample_plan(source_sample_rate: int) -> ResamplePlan:
    divisor = math.gcd(source_sample_rate, TARGET_SAMPLE_RATE)
    up = TARGET_SAMPLE_RATE // divisor
    down = source_sample_rate // divisor
    max_rate = max(up, down)
    half_len = 10 * max_rate
    window = firwin(2 * half_len + 1, 1.0 / max_rate, window=("kaiser", 5.0)).astype(np.float32)
    return ResamplePlan(up=up, down=down, window=window)


def resample_audio(samples: np.ndarray, source_sample_rate: int) -> np.ndarray:
    if source_sample_rate == TARGET_SAMPLE_RATE:
        return np.ascontiguousarray(samples, dtype=np.float32)
    plan = get_resample_plan(source_sample_rate)
    output = resample_poly(samples, plan.up, plan.down, window=plan.window)
    return np.ascontiguousarray(output, dtype=np.float32)


def decode_audio(data: bytes, name: str, settings: Settings) -> AudioInput:
    try:
        with sf.SoundFile(BytesIO(data)) as audio_file:
            if not MIN_SAMPLE_RATE <= audio_file.samplerate <= MAX_SAMPLE_RATE:
                raise ServiceError(422, "invalid_sample_rate", "Audio sample rate is outside the supported range")
            if not 1 <= audio_file.channels <= MAX_CHANNELS:
                raise ServiceError(422, "invalid_channel_count", "Audio channel count is outside the supported range")
            duration_seconds = audio_file.frames / audio_file.samplerate
            if duration_seconds <= 0:
                raise ServiceError(422, "empty_audio", "Audio contains no samples")
            if duration_seconds > settings.max_audio_seconds:
                raise ServiceError(
                    413,
                    "audio_too_long",
                    "Audio duration exceeds the configured limit",
                    {"max_seconds": settings.max_audio_seconds},
                )
            samples = audio_file.read(dtype="float32", always_2d=True)
            source_sample_rate = audio_file.samplerate
    except ServiceError:
        raise
    except (RuntimeError, sf.LibsndfileError, ValueError) as exc:
        raise ServiceError(422, "invalid_audio", "Audio could not be decoded") from exc

    mono = samples.mean(axis=1, dtype=np.float32)
    if not np.isfinite(mono).all():
        raise ServiceError(422, "invalid_audio_samples", "Audio contains non-finite samples")
    resampled = resample_audio(mono, source_sample_rate)
    return AudioInput(
        name=name,
        samples=resampled,
        duration_seconds=duration_seconds,
        source_sample_rate=source_sample_rate,
    )


async def read_upload(upload: UploadFile, settings: Settings) -> AudioInput:
    content_type = (upload.content_type or "application/octet-stream").lower()
    if content_type not in settings.allowed_content_types:
        raise ServiceError(
            415,
            "unsupported_audio_type",
            "Upload content type is not allowed",
            {"content_type": content_type},
        )

    chunks: list[bytes] = []
    total = 0
    try:
        while chunk := await upload.read(settings.upload_chunk_bytes):
            total += len(chunk)
            if total > settings.max_file_bytes:
                raise ServiceError(
                    413,
                    "file_too_large",
                    "Upload exceeds the configured byte limit",
                    {"max_bytes": settings.max_file_bytes},
                )
            chunks.append(chunk)
    finally:
        await upload.close()

    if total == 0:
        raise ServiceError(422, "empty_upload", "Upload is empty")
    return decode_audio(b"".join(chunks), upload.filename or "audio", settings)
