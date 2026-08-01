# CPU ASR service runbook

## Scope

This is the local PyTorch CPU baseline. It loads SenseVoiceSmall and FSMN-VAD once during application lifespan, sends short audio directly to ASR, and uses VAD segmentation only when audio exceeds 30 seconds.

The service defaults to `127.0.0.1:50000`. Do not change it to `0.0.0.0` without separately configuring the NixOS firewall, access control, and a real LAN test.

## Environment and dependency sync

```bash
devenv shell -- true
dev-guard quick
devenv shell -- uv sync --locked
```

The first Nix profile build may need the workstation's official-cache proxy fallback:

```bash
net-proxy env NIX_CONFIG='substituters = https://cache.nixos.org/' devenv shell -- true
```

This is a one-command network override, not a second repository entrypoint.

## Start

Foreground:

```bash
devenv shell -- serve
```

Offline/cache-only validation:

```bash
SENSEVOICE_OFFLINE=1 devenv shell -- serve
```

The model cache is external to Git under `~/.cache/modelscope/models/`. Never commit model weights.

## Health and readiness

```bash
curl -fsS http://127.0.0.1:50000/health | jq
curl -fsS http://127.0.0.1:50000/ready | jq
ss -ltnp | rg ':50000'
```

`/health` proves the HTTP process is alive. `/ready` returns HTTP 503 until model and VAD loading succeed, and includes a diagnostic `load_error` when startup loading fails.

## User service

Install the CPU-only, offline-after-cache user unit:

```bash
install -Dm644 contrib/sensevoice.service \
  ~/.config/systemd/user/sensevoice.service
systemctl --user daemon-reload
systemctl --user enable --now sensevoice.service
systemctl --user status sensevoice.service --no-pager
```

The unit starts through the canonical `devenv shell --` entrypoint, binds only
`127.0.0.1:50000`, and requires the model cache to exist because
`SENSEVOICE_OFFLINE=1` is set.

## Transcribe

```bash
curl -fsS \
  -F 'files=@/path/to/audio.wav;type=audio/wav' \
  -F 'keys=voice-input' \
  -F 'lang=zh' \
  -F 'use_itn=true' \
  http://127.0.0.1:50000/api/v1/asr | jq
```

The compatibility response keeps `result`, `key`, `text`, `raw_text`, and `clean_text`. The additional `meta.inference_ms` and `meta.request_id` fields are backward-compatible diagnostics.

## Stop

For a foreground server, press `Ctrl+C` and wait for `Application shutdown complete`. Verify the listener is gone:

```bash
ss -ltnp | rg ':50000' || true
```

## CPU-only container

The container is also CPU-only. The process listens on all interfaces inside
the container, while Compose publishes it only on host loopback.

```bash
docker compose config
docker compose build sensevoice
docker compose up -d sensevoice
curl -fsS http://127.0.0.1:50000/health | jq
docker compose down
```

The named `sensevoice-models` volume persists ModelScope weights. The image does
not contain CUDA, request a GPU, or publish port 50000 on LAN interfaces.

On this workstation, if direct Debian/Python package traffic is blocked, the
validated one-command build override is:

```bash
net-proxy env sh -c \
  'docker build --network host \
    --build-arg HTTP_PROXY --build-arg HTTPS_PROXY \
    --build-arg ALL_PROXY --build-arg NO_PROXY \
    -t sensevoice-cpu:local .'
docker compose up -d --no-build sensevoice
```

The proxy is scoped to the build command and is not persisted in image
environment variables.

## Logs and overload behavior

Uvicorn output contains JSON request-completion records with method, path, status, request ID, and duration. Responses also return `X-Request-ID`.

Default inference concurrency is one. A request that cannot acquire the slot within 50 ms receives HTTP 429. A timed-out native thread keeps its slot until it actually exits, preventing timeout-driven overcommit.

## Configuration

| Variable | Default | Meaning |
| --- | ---: | --- |
| `SENSEVOICE_DEVICE` | `cpu` | Other values are rejected by this baseline |
| `SENSEVOICE_HOST` | `127.0.0.1` | Listen address |
| `SENSEVOICE_PORT` | `50000` | Listen port |
| `SENSEVOICE_OFFLINE` | `false` | Resolve both model IDs with `local_files_only=True` and disable update checks |
| `SENSEVOICE_NUM_THREADS` | `0` | `0` keeps Torch auto-selection; measured auto baseline was 8 |
| `SENSEVOICE_MAX_FILES` | `4` | Files per request |
| `SENSEVOICE_MAX_FILE_BYTES` | `26214400` | Bytes per file |
| `SENSEVOICE_MAX_AUDIO_SECONDS` | `1800` | Decoded duration per file |
| `SENSEVOICE_SHORT_AUDIO_SECONDS` | `30` | Direct-ASR/VAD split |
| `SENSEVOICE_MAX_CONCURRENCY` | `1` | Native inference workers |
| `SENSEVOICE_QUEUE_TIMEOUT_SECONDS` | `0.05` | Capacity wait before HTTP 429 |
| `SENSEVOICE_INFERENCE_TIMEOUT_SECONDS` | `300` | Request timeout before HTTP 504 |

## 2026-07-13 measured baseline

Machine: Ryzen 7 4800H, Torch auto-selected 8 threads. These are single observations, not P50/P95 or a thread optimum.

| Path | Audio | Duration | Inference | RTF | HTTP total |
| --- | --- | ---: | ---: | ---: | ---: |
| Direct ASR | cached `zh.mp3` | 5.62 s | 0.42 s | 0.075 | 0.48 s |
| FSMN-VAD + ASR | cached `vad_example.wav` | 70.47 s | 4.63 s | 0.066 | 4.66 s |

Observed ready-process RSS after both requests: about 3.18 GiB. The short output was `开放时间早上9点至下午5点。`. This validates one Chinese short/long workflow only; it does not establish quality parity, concurrency limits, P50/P95, or optimal thread count.

Repeated warm inference measurements, after one unmeasured warm-up:

| Path | Runs | P50 | P95 | Mean RTF | Aggregate process CPU | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct ASR | 20 | 0.376 s | 0.382 s | 0.067 | 387% | 3,212 MiB |
| FSMN-VAD + ASR | 5 | 4.953 s | 5.277 s | 0.071 | 370% | same process |

The CPU percentage is process CPU time divided by wall time, so 387% means an
average of about 3.87 fully occupied logical CPUs during the measured interval.
The configured and verified service concurrency ceiling is one; a second
simultaneous request receives HTTP 429 after the bounded queue timeout. These
local distributions do not predict multi-user capacity.

The real-model HTTP integration test is explicit because it requires about 900
MiB of cached weights and roughly 3.2 GiB of RAM:

```bash
SENSEVOICE_OFFLINE=1 SENSEVOICE_RUN_MODEL_TESTS=1 \
  devenv shell -- uv run pytest -q tests/test_model_integration.py
```

The frozen short golden allows only an optional terminal Chinese full stop.
The long test tiles the same real WAV past the 30-second threshold and verifies
the VAD request path through the public HTTP contract.

## Upgrade and rollback

Before changing Torch, FunASR, the model revision, or the compatibility frontend:

1. Preserve `uv.lock` and the measured output above as the known-good boundary.
2. Change only one main variable.
3. Run `dev-guard deep`, real short/long requests, and golden-audio comparisons.
4. If behavior regresses, restore the previous lock and code revision before further experiments.
