import torch

from sensevoice_service.audio import resample_audio


def resample(waveform: torch.Tensor, orig_freq: int, new_freq: int) -> torch.Tensor:
    if orig_freq == new_freq:
        return waveform
    original_shape = waveform.shape
    flattened = waveform.detach().to(device="cpu", dtype=torch.float32).reshape(-1, original_shape[-1])
    rows = [torch.from_numpy(resample_audio(row.numpy(), orig_freq)) for row in flattened]
    result = torch.stack(rows).reshape(*original_shape[:-1], -1)
    return result.to(device=waveform.device, dtype=waveform.dtype)
