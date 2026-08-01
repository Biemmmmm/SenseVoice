import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name)
    value = default if raw is None else int(raw)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    value = default if raw is None else float(raw)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


@dataclass(frozen=True, slots=True)
class Settings:
    device: str = "cpu"
    host: str = "127.0.0.1"
    port: int = 50000
    model: str = "iic/SenseVoiceSmall"
    vad_model: str = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
    offline: bool = False
    num_threads: int = 0
    max_files: int = 4
    max_file_bytes: int = 25 * 1024 * 1024
    max_audio_seconds: float = 30 * 60
    short_audio_seconds: float = 30.0
    max_concurrency: int = 1
    queue_timeout_seconds: float = 0.05
    inference_timeout_seconds: float = 300.0
    upload_chunk_bytes: int = 1024 * 1024
    allowed_content_types: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                "application/octet-stream",
                "audio/flac",
                "audio/mpeg",
                "audio/ogg",
                "audio/wav",
                "audio/x-flac",
                "audio/x-wav",
            }
        )
    )

    def __post_init__(self) -> None:
        if self.device != "cpu":
            raise ValueError("The workstation baseline only supports SENSEVOICE_DEVICE=cpu")
        if not 1 <= self.port <= 65535:
            raise ValueError("SENSEVOICE_PORT must be between 1 and 65535")
        if self.max_files < 1 or self.max_file_bytes < 1 or self.upload_chunk_bytes < 1:
            raise ValueError("Upload limits must be positive")
        if self.max_audio_seconds <= 0 or self.short_audio_seconds <= 0:
            raise ValueError("Audio duration limits must be positive")
        if self.short_audio_seconds > self.max_audio_seconds:
            raise ValueError("short_audio_seconds cannot exceed max_audio_seconds")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        if self.queue_timeout_seconds < 0 or self.inference_timeout_seconds <= 0:
            raise ValueError("Timeouts must be non-negative and inference timeout must be positive")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            device=os.getenv("SENSEVOICE_DEVICE", "cpu"),
            host=os.getenv("SENSEVOICE_HOST", "127.0.0.1"),
            port=_env_int("SENSEVOICE_PORT", 50000, minimum=1),
            model=os.getenv("SENSEVOICE_MODEL", "iic/SenseVoiceSmall"),
            vad_model=os.getenv(
                "SENSEVOICE_VAD_MODEL",
                "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
            ),
            offline=_env_bool("SENSEVOICE_OFFLINE", False),
            num_threads=_env_int("SENSEVOICE_NUM_THREADS", 0),
            max_files=_env_int("SENSEVOICE_MAX_FILES", 4, minimum=1),
            max_file_bytes=_env_int("SENSEVOICE_MAX_FILE_BYTES", 25 * 1024 * 1024, minimum=1),
            max_audio_seconds=_env_float("SENSEVOICE_MAX_AUDIO_SECONDS", 30 * 60, minimum=0.001),
            short_audio_seconds=_env_float("SENSEVOICE_SHORT_AUDIO_SECONDS", 30.0, minimum=0.001),
            max_concurrency=_env_int("SENSEVOICE_MAX_CONCURRENCY", 1, minimum=1),
            queue_timeout_seconds=_env_float("SENSEVOICE_QUEUE_TIMEOUT_SECONDS", 0.05),
            inference_timeout_seconds=_env_float("SENSEVOICE_INFERENCE_TIMEOUT_SECONDS", 300.0, minimum=0.001),
        )
