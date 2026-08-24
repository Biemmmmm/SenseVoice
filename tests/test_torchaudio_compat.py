import io

import torch

import torchaudio
import torchaudio.compliance.kaldi as kaldi


def test_load_and_resample_compatibility(wav_bytes) -> None:
    waveform, sample_rate = torchaudio.load(io.BytesIO(wav_bytes(sample_rate=8_000)))
    resampled = torchaudio.transforms.Resample(sample_rate, 16_000)(waveform)

    assert waveform.shape[0] == 1
    assert resampled.shape[-1] == waveform.shape[-1] * 2


def test_kaldi_fbank_returns_finite_features() -> None:
    waveform = torch.zeros((1, 16_000), dtype=torch.float32)
    features = kaldi.fbank(
        waveform,
        num_mel_bins=80,
        sample_frequency=16_000,
        dither=0.0,
        energy_floor=0.0,
        window_type="hamming",
    )

    assert features.shape[1] == 80
    assert torch.isfinite(features).all()


def test_funasr_imports_with_compatibility_layer() -> None:
    import funasr

    assert funasr.__version__ == "1.3.14"
