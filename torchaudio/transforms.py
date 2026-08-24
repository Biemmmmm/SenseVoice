import torch

from .functional import resample


class Resample:
    def __init__(self, orig_freq: int, new_freq: int, **_kwargs: object) -> None:
        self.orig_freq = orig_freq
        self.new_freq = new_freq

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        return resample(waveform, self.orig_freq, self.new_freq)
