from os import PathLike
from typing import BinaryIO

import soundfile as sf
import torch


def load(uri: str | PathLike[str] | BinaryIO) -> tuple[torch.Tensor, int]:
    samples, sample_rate = sf.read(uri, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(samples.T.copy())
    return waveform, sample_rate
