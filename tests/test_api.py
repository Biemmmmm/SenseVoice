import threading
import time

from fastapi.testclient import TestClient

from sensevoice_service.app import create_app
from sensevoice_service.config import Settings


class FakeBackend:
    def __init__(self, *, delay: float = 0.0, gate: threading.Event | None = None) -> None:
        self.delay = delay
        self.gate = gate
        self.started = threading.Event()
        self.ready = False
        self.load_error = None
        self.calls = []

    def load(self) -> None:
        self.ready = True

    def close(self) -> None:
        self.ready = False

    def status(self) -> dict[str, object]:
        return {"ready": self.ready, "load_error": self.load_error, "model": "fake", "vad_model": "fake"}

    def transcribe(self, audios, language: str, use_itn: bool) -> list[dict[str, object]]:
        self.calls.append((audios, language, use_itn))
        self.started.set()
        if self.gate is not None:
            self.gate.wait(timeout=2)
        if self.delay:
            time.sleep(self.delay)
        return [{"key": audio.name, "text": "测试"} for audio in audios]


def _upload(wav_bytes, *, name: str = "sample.wav", content_type: str = "audio/wav"):
    return (name, wav_bytes(), content_type)


def test_health_ready_and_asr_contract(wav_bytes) -> None:
    backend = FakeBackend()
    app = create_app(Settings(), backend)

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "ready": True}
        assert client.get("/ready").status_code == 200
        response = client.post(
            "/api/v1/asr",
            files=[("files", _upload(wav_bytes))],
            data={"keys": "voice-input", "lang": "zh", "use_itn": "true"},
        )

    assert response.status_code == 200
    assert response.json()["result"] == [{"key": "voice-input", "text": "测试"}]
    assert response.headers["x-request-id"]
    assert backend.calls[0][1:] == ("zh", True)


def test_rejects_key_count_mismatch(wav_bytes) -> None:
    app = create_app(Settings(), FakeBackend())
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/asr",
            files=[("files", _upload(wav_bytes)), ("files", _upload(wav_bytes, name="two.wav"))],
            data={"keys": "only-one"},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "keys_mismatch"


def test_rejects_file_size_and_content_type(wav_bytes) -> None:
    settings = Settings(max_file_bytes=32)
    app = create_app(settings, FakeBackend())
    with TestClient(app) as client:
        too_large = client.post("/api/v1/asr", files=[("files", _upload(wav_bytes))])
        unsupported = client.post(
            "/api/v1/asr",
            files=[("files", _upload(wav_bytes, content_type="text/plain"))],
        )

    assert too_large.status_code == 413
    assert too_large.json()["error"]["code"] == "file_too_large"
    assert unsupported.status_code == 415
    assert unsupported.json()["error"]["code"] == "unsupported_audio_type"


def test_overload_returns_429_without_queueing(wav_bytes) -> None:
    gate = threading.Event()
    backend = FakeBackend(gate=gate)
    settings = Settings(queue_timeout_seconds=0.01)
    app = create_app(settings, backend)

    with TestClient(app) as client:
        holder: dict[str, object] = {}

        def first_request() -> None:
            holder["response"] = client.post("/api/v1/asr", files=[("files", _upload(wav_bytes))])

        thread = threading.Thread(target=first_request)
        thread.start()
        assert backend.started.wait(timeout=1)
        overloaded = client.post("/api/v1/asr", files=[("files", _upload(wav_bytes))])
        gate.set()
        thread.join(timeout=2)

    assert overloaded.status_code == 429
    assert overloaded.json()["error"]["code"] == "inference_overloaded"
    assert holder["response"].status_code == 200


def test_timeout_keeps_capacity_reserved_until_worker_finishes(wav_bytes) -> None:
    backend = FakeBackend(delay=0.08)
    settings = Settings(inference_timeout_seconds=0.01, queue_timeout_seconds=0.01)
    app = create_app(settings, backend)

    with TestClient(app) as client:
        timed_out = client.post("/api/v1/asr", files=[("files", _upload(wav_bytes))])
        overloaded = client.post("/api/v1/asr", files=[("files", _upload(wav_bytes))])
        time.sleep(0.1)
        backend.delay = 0
        recovered = client.post("/api/v1/asr", files=[("files", _upload(wav_bytes))])

    assert timed_out.status_code == 504
    assert timed_out.json()["error"]["code"] == "inference_timeout"
    assert overloaded.status_code == 429
    assert recovered.status_code == 200
