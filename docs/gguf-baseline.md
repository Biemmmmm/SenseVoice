# GGUF CPU baseline

## Scope

This is an explicitly experimental batch-CLI baseline. It does not replace the
long-running PyTorch/FastAPI path: the current GGUF program reloads weights for
every process and cannot report streaming first-token latency.

Measured on 2026-07-13 on the Ryzen 7 4800H workstation. All commands entered
through `devenv shell --` and used the repository source at
`170a01e1685f7a9822c0f6c11a6948408b8ede82`.

## Build

```bash
devenv shell -- net-proxy cmake \
  -S runtime/llama.cpp \
  -B runtime/llama.cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON
devenv shell -- cmake --build runtime/llama.cpp/build -j 8
```

The Nix compiler wrapper removed `-march=native` because native CPU flags are
forbidden by its reproducibility policy. The measured binary is therefore a
generic release build, not an AVX2-tuned result. The current SenseVoice CLI also
hard-codes eight backend threads in `funasr-sensevoice.cpp`; eight is verified
usable here, but has not been established as the optimum.

## Model artifacts

Only the required official artifacts were fetched. They remain Git-ignored
under `runtime/llama.cpp/tests/models/`.

| Artifact | Size | SHA-256 |
| --- | ---: | --- |
| `sensevoice-small-q8.gguf` | 243 MiB | `4ae45c94422de949b387e2e0fb10d7e14e4c42c69db30c3444ecc7d4b844b7c5` |
| `sensevoice-small-f16.gguf` | 449 MiB | `2389039651f4574dbd674f1f1e296b8b1147b2e19a5fd9c2cd69e82669c78d8e` |
| `fsmn-vad.gguf` | 1.7 MiB | `1270f2559c495f4e7b6e739541151027d360761a3fda43fc147034f5719f5479` |

Verify after download:

```bash
sha256sum runtime/llama.cpp/tests/models/*.gguf
```

## Same-audio comparison

The short input is the cached official `zh.mp3`, converted to mono 16 kHz WAV
(5.62 seconds). The long input is the cached official `vad_example.wav` (70.47
seconds). The PyTorch rows use one freshly started offline process; the GGUF
rows use one fresh CLI process per row. These are single observations, not
P50/P95 distributions.

| Runtime | Audio | Model load/startup | Inference | End to end | RTF | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch | short | 14.87 s once | 0.38 s | 0.38 s warm | 0.068 | 3,211 MiB process peak after both inputs |
| PyTorch + VAD | long | reused | 4.53 s | 4.53 s warm | 0.064 | same process |
| GGUF Q8 | short | about 0.18 s | 0.48 s | 0.66 s | 0.085 | 276 MiB |
| GGUF Q8 + VAD | long | about 0.19 s | 9.32 s | 9.51 s | 0.132 | 364 MiB |
| GGUF F16 | short | about 0.30 s | 2.87 s | 3.17 s | 0.511 | 482 MiB |
| GGUF F16 + VAD | long | about 0.34 s | 45.94 s | 46.28 s | 0.652 | 572 MiB |

For the GGUF batch CLI, "model load/startup" is the approximate difference
between process wall time and its internal `[sensevoice] done` timer. There is
no first-packet metric because this CLI returns only after the batch completes.

Short recognition text:

| Runtime | Text |
| --- | --- |
| PyTorch | `开放时间早上9点至下午5点。` |
| GGUF Q8 | `开饭时间早上9点至下午5点。` |
| GGUF F16 | `开放时间早上九点至下午五点` |

Q8 fails the current quality gate on this sample despite its speed and memory
advantage. F16 preserves the key phrase but is much slower than the PyTorch
baseline. Neither GGUF path is promoted as the service default.

## Runtime regression

```bash
devenv shell -- bash -lc \
  'cd runtime/llama.cpp && ./tests/run_regression.sh'
```

Observed result: FSMN-VAD and SenseVoice F16 passed their frozen goldens;
Paraformer and Nano were skipped because their unrelated binaries were not
built.

## Coverage observations

Additional short inputs used the cached official English and Cantonese examples,
plus deterministic three-second silence and low-amplitude white-noise WAVs.

| Input | PyTorch | GGUF Q8 | GGUF F16 |
| --- | --- | --- | --- |
| English | correct `gold` | incorrect `code` | correct `gold` |
| Cantonese | expected sentence | expected sentence | expected sentence |
| Silence | hallucinated `그.` | hallucinated `I.` | empty |
| White noise | hallucinated `그.` | hallucinated `그.` | empty |

The service still needs an explicit no-speech policy; VAD or confidence gating
must reject silence/noise before PyTorch can be promoted for hands-free input.
Thread tuning also remains open.
