import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import replace
from enum import StrEnum
from functools import partial
from typing import Annotated

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse

from .audio import read_upload
from .backend import Backend, SenseVoiceBackend
from .config import Settings
from .errors import ServiceError

logger = logging.getLogger("uvicorn.error.sensevoice")


class Language(StrEnum):
    auto = "auto"
    zh = "zh"
    en = "en"
    yue = "yue"
    ja = "ja"
    ko = "ko"
    nospeech = "nospeech"


def _error_body(request: Request, code: str, message: str, details: object | None = None) -> dict[str, object]:
    error: dict[str, object] = {"code": code, "message": message}
    if details:
        error["details"] = details
    return {"error": error, "request_id": request.state.request_id}


def _keys_for(files: list[UploadFile], keys: str | None) -> list[str]:
    if keys is None or not keys.strip():
        return [upload.filename or f"audio-{index}" for index, upload in enumerate(files)]
    parsed = [key.strip() for key in keys.split(",")]
    if len(parsed) != len(files) or any(not key for key in parsed):
        raise ServiceError(422, "keys_mismatch", "keys must contain one non-empty value per uploaded file")
    return parsed


def create_app(settings: Settings | None = None, backend: Backend | None = None) -> FastAPI:
    app_settings = settings or Settings.from_env()
    model_backend = backend or SenseVoiceBackend(app_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.inference_slots = asyncio.BoundedSemaphore(app_settings.max_concurrency)
        app.state.inference_pool = ThreadPoolExecutor(
            max_workers=app_settings.max_concurrency,
            thread_name_prefix="sensevoice-inference",
        )
        await asyncio.to_thread(model_backend.load)
        yield
        model_backend.close()
        app.state.inference_pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="SenseVoice CPU ASR", version="1.0.0", lifespan=lifespan)
    app.state.settings = app_settings
    app.state.backend = model_backend

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id", "")[:128] or uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["x-request-id"] = request_id
            return response
        finally:
            logger.info(
                json.dumps(
                    {
                        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                        "method": request.method,
                        "path": request.url.path,
                        "request_id": request_id,
                        "status_code": status_code,
                    },
                    ensure_ascii=False,
                )
            )

    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(request, exc.code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=_error_body(request, "validation_error", "Request validation failed", exc.errors()),
        )

    @app.get("/", response_class=HTMLResponse)
    async def root() -> str:
        return "<a href='./docs'>Documents of API</a>"

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {"status": "ok", "ready": model_backend.ready}

    @app.get("/ready")
    async def ready(request: Request) -> JSONResponse:
        status = model_backend.status()
        if not model_backend.ready:
            return JSONResponse(
                status_code=503,
                content={
                    **_error_body(request, "model_not_ready", "SenseVoice model is not ready"),
                    "backend": status,
                },
            )
        return JSONResponse(content={"status": "ready", "backend": status})

    @app.post("/api/v1/asr")
    async def turn_audio_to_text(
        request: Request,
        files: Annotated[list[UploadFile], File(description="Supported audio uploads")],
        keys: Annotated[str | None, Form(description="Comma-separated name for each audio")] = None,
        lang: Annotated[Language, Form(description="Language of audio content")] = Language.auto,
        use_itn: Annotated[bool, Form(description="Apply inverse text normalization")] = False,
    ) -> dict[str, object]:
        if len(files) > app_settings.max_files:
            raise ServiceError(
                413,
                "too_many_files",
                "Request contains too many files",
                {"max_files": app_settings.max_files},
            )
        resolved_keys = _keys_for(files, keys)
        audios = [
            replace(await read_upload(upload, app_settings), name=key)
            for upload, key in zip(files, resolved_keys, strict=True)
        ]

        if not model_backend.ready:
            raise ServiceError(503, "model_not_ready", "SenseVoice model is not ready")

        try:
            await asyncio.wait_for(
                app.state.inference_slots.acquire(),
                timeout=app_settings.queue_timeout_seconds,
            )
        except TimeoutError as exc:
            raise ServiceError(429, "inference_overloaded", "Inference capacity is busy") from exc

        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        inference_future = loop.run_in_executor(
            app.state.inference_pool,
            partial(model_backend.transcribe, audios, lang.value, use_itn),
        )
        release_on_return = True
        try:
            try:
                result = await asyncio.wait_for(
                    asyncio.shield(inference_future),
                    timeout=app_settings.inference_timeout_seconds,
                )
            except TimeoutError as exc:
                release_on_return = False
                inference_future.add_done_callback(lambda _future: app.state.inference_slots.release())
                raise ServiceError(504, "inference_timeout", "Inference exceeded the configured timeout") from exc
            except Exception as exc:
                logger.exception("inference_failed request_id=%s", request.state.request_id)
                raise ServiceError(500, "inference_failed", "SenseVoice inference failed") from exc
        finally:
            if release_on_return:
                app.state.inference_slots.release()

        return {
            "result": result,
            "meta": {
                "inference_ms": round((time.perf_counter() - started) * 1000, 2),
                "request_id": request.state.request_id,
            },
        }

    return app
