# TorchAudio compatibility boundary

The workstation service pins official CPU-only `torch==2.12.1`. TorchAudio stopped publishing matching releases after its 2.9 line, but FunASR 1.3.14 still imports TorchAudio unconditionally and uses `torchaudio.compliance.kaldi.fbank` in its waveform frontend.

Installing `torchaudio==2.9.1` with `--no-deps` is not an accepted workaround: its compiled extension targets a different Torch release and would create an unverified ABI combination.

This repository therefore owns a deliberately narrow `torchaudio` compatibility package:

- `load`: SoundFile, CPU only
- `transforms.Resample` / `functional.resample`: the repository's cached SciPy polyphase resampler
- `compliance.kaldi.fbank`: `kaldi-native-fbank`, matching the implementation already used by `utils/frontend.py`

The package is not a general TorchAudio replacement. New FunASR use sites must not be added to it without a focused test and real transcription comparison. If FunASR removes the unconditional dependency or a compatible official TorchAudio release returns, delete this layer after the same golden-audio gates pass.
