import re
from datetime import UTC, datetime
from typing import Protocol

from .audio import AudioInput
from .config import Settings

TAG_PATTERN = re.compile(r"<\|.*?\|>")


class Backend(Protocol):
    @property
    def ready(self) -> bool: ...

    @property
    def load_error(self) -> str | None: ...

    def load(self) -> None: ...

    def close(self) -> None: ...

    def status(self) -> dict[str, object]: ...

    def transcribe(self, audios: list[AudioInput], language: str, use_itn: bool) -> list[dict[str, object]]: ...


class SenseVoiceBackend:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None
        self._torch = None
        self._postprocess = None
        self._loaded_at: str | None = None
        self._load_error: str | None = None

    @property
    def ready(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def load(self) -> None:
        try:
            import torch
            from funasr import AutoModel
            from funasr.utils.postprocess_utils import rich_transcription_postprocess

            if self.settings.num_threads:
                torch.set_num_threads(self.settings.num_threads)
            model_reference = self.settings.model
            vad_reference = self.settings.vad_model
            if self.settings.offline:
                from modelscope.hub.snapshot_download import snapshot_download

                model_reference = snapshot_download(model_reference, local_files_only=True)
                vad_reference = snapshot_download(vad_reference, local_files_only=True)
            kwargs: dict[str, object] = {
                "disable_pbar": True,
                "device": self.settings.device,
                "model": model_reference,
                "trust_remote_code": True,
                "vad_kwargs": {"max_single_segment_time": 30_000},
                "vad_model": vad_reference,
            }
            if self.settings.offline:
                kwargs["disable_update"] = True
            self._model = AutoModel(**kwargs)
            self._torch = torch
            self._postprocess = rich_transcription_postprocess
            self._loaded_at = datetime.now(UTC).isoformat()
            self._load_error = None
        except Exception as exc:
            self._model = None
            self._load_error = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        self._model = None

    def status(self) -> dict[str, object]:
        return {
            "device": self.settings.device,
            "load_error": self._load_error,
            "loaded_at": self._loaded_at,
            "model": self.settings.model,
            "ready": self.ready,
            "vad_model": self.settings.vad_model,
        }

    def transcribe(self, audios: list[AudioInput], language: str, use_itn: bool) -> list[dict[str, object]]:
        if self._model is None or self._torch is None or self._postprocess is None:
            raise RuntimeError("SenseVoice model is not ready")

        results: list[dict[str, object]] = []
        with self._torch.inference_mode():
            for audio in audios:
                if audio.duration_seconds <= self.settings.short_audio_seconds:
                    generated = self._model.inference(
                        audio.samples,
                        key=[audio.name],
                        language=language,
                        use_itn=use_itn,
                        batch_size_s=60,
                    )
                else:
                    generated = self._model.generate(
                        input=audio.samples,
                        language=language,
                        use_itn=use_itn,
                        batch_size_s=60,
                        merge_vad=True,
                    )
                for item in generated:
                    normalized = dict(item)
                    raw_text = str(normalized.get("text", ""))
                    normalized["key"] = audio.name
                    normalized["raw_text"] = raw_text
                    normalized["clean_text"] = TAG_PATTERN.sub("", raw_text)
                    normalized["text"] = self._postprocess(raw_text)
                    results.append(normalized)
        return results
