# Workstation CPU ASR baseline

Captured on 2026-07-13 before the workstation adaptation changed the environment or runtime path.

## Source and machine

- Repository head: `170a01e1685f7a9822c0f6c11a6948408b8ede82`
- Upstream baseline: `FunAudioLLM/SenseVoice@35a9b45369f72f79083f1d98ee78175f0ea53eed`
- Branch: `workstation/cpu-asr`
- OS: NixOS 25.11, x86_64
- CPU: AMD Ryzen 7 4800H, 8 cores / 16 threads, AVX2
- Memory: 62 GiB
- GPU policy: CPU baseline; no CUDA and no unofficial Renoir/Vega ROCm default
- Golden runtime sample SHA-256: `ea03e1f473ad1618a03da3327a545369cb8f6f06cb0f4115535e5a866167d47e`

## Pre-change configuration

- System Python was 3.13.11; the repository had no declared project Python environment or lock file.
- `cmake` and `ffmpeg` were not available in the ambient shell.
- `requirements.txt` used ranges and did not provide a reproducible CPU-only resolver path.
- `api.py` loaded the model during module import, defaulted to `cuda:0`, performed blocking inference in the async route, and listened on `0.0.0.0` when run directly.
- The Docker path used a CUDA base image and `gpus: all`; it was not a CPU baseline.
- The GGUF runtime source existed, but there was no local build or model cache in the repository.

## Last known checks

```text
python3 -m compileall -q api.py model.py utils  # PASS
git diff --check                               # PASS
```

This proves only Python syntax and patch hygiene. It does not prove model loading, inference correctness, latency, VAD, service health, GGUF buildability, or offline restart.

## Dependency decision

The official CPU wheel index publishes `torch==2.12.1` for CPython 3.12, but TorchAudio stopped publishing matching releases after the 2.9 line. Therefore this baseline must not claim a compatible `torch==2.12.1` / `torchaudio` pair exists. The workstation path pins the secure CPU-only Torch wheel and moves service audio decode/resampling to `soundfile` plus SciPy. Model behavior must be validated separately before promotion.

## Canonical validation commands

```bash
devenv shell -- true
dev-guard quick
dev-guard deep
devenv shell -- uv run pytest -q
```
