import kaldi_native_fbank as knf
import numpy as np
import torch


def fbank(
    waveform: torch.Tensor,
    *,
    blackman_coeff: float = 0.42,
    channel: int = -1,
    dither: float = 0.0,
    energy_floor: float = 1.0,
    frame_length: float = 25.0,
    frame_shift: float = 10.0,
    high_freq: float = 0.0,
    htk_compat: bool = False,
    low_freq: float = 20.0,
    min_duration: float = 0.0,
    num_mel_bins: int = 23,
    preemphasis_coefficient: float = 0.97,
    raw_energy: bool = True,
    remove_dc_offset: bool = True,
    round_to_power_of_two: bool = True,
    sample_frequency: float = 16_000.0,
    snip_edges: bool = True,
    subtract_mean: bool = False,
    use_energy: bool = False,
    use_log_fbank: bool = True,
    use_power: bool = True,
    vtln_high: float = -500.0,
    vtln_low: float = 100.0,
    vtln_warp: float = 1.0,
    window_type: str = "povey",
) -> torch.Tensor:
    del blackman_coeff, min_duration, subtract_mean
    if waveform.ndim != 2:
        raise ValueError("waveform must have shape (channel, time)")
    if channel >= waveform.shape[0]:
        raise ValueError("channel index is out of range")
    selected = waveform[channel if channel >= 0 else 0]

    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = sample_frequency
    opts.frame_opts.dither = dither
    opts.frame_opts.frame_length_ms = frame_length
    opts.frame_opts.frame_shift_ms = frame_shift
    opts.frame_opts.preemph_coeff = preemphasis_coefficient
    opts.frame_opts.remove_dc_offset = remove_dc_offset
    opts.frame_opts.round_to_power_of_two = round_to_power_of_two
    opts.frame_opts.snip_edges = snip_edges
    opts.frame_opts.window_type = window_type
    opts.mel_opts.high_freq = high_freq
    opts.mel_opts.low_freq = low_freq
    opts.mel_opts.num_bins = num_mel_bins
    opts.mel_opts.vtln_high = vtln_high
    opts.mel_opts.vtln_low = vtln_low
    opts.energy_floor = energy_floor
    opts.htk_compat = htk_compat
    opts.raw_energy = raw_energy
    opts.use_energy = use_energy
    opts.use_log_fbank = use_log_fbank
    opts.use_power = use_power

    extractor = knf.OnlineFbank(opts)
    samples = selected.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    extractor.accept_waveform(sample_frequency, samples.tolist())
    extractor.input_finished()
    frames = [extractor.get_frame(index) for index in range(extractor.num_frames_ready)]
    if not frames:
        return torch.empty((0, num_mel_bins), dtype=waveform.dtype, device=waveform.device)
    features = torch.from_numpy(np.asarray(frames, dtype=np.float32))
    if vtln_warp != 1.0:
        raise ValueError("vtln_warp values other than 1.0 are not supported")
    return features.to(device=waveform.device, dtype=waveform.dtype)
