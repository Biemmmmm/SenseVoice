import torch

from model import SinusoidalPositionEncoder


def test_sinusoidal_position_encoder_is_initialized_as_torch_module() -> None:
    encoder = SinusoidalPositionEncoder()
    inputs = torch.zeros((1, 4, 80), dtype=torch.float32)

    output = encoder(inputs)

    assert encoder.state_dict() == {}
    assert output.shape == inputs.shape
    assert torch.isfinite(output).all()
