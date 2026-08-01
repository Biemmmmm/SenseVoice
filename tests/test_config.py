import pytest

from sensevoice_service.config import Settings


def test_defaults_are_cpu_and_loopback() -> None:
    settings = Settings()

    assert settings.device == "cpu"
    assert settings.host == "127.0.0.1"
    assert settings.port == 50000


def test_non_cpu_device_is_not_silently_accepted() -> None:
    with pytest.raises(ValueError, match="only supports"):
        Settings(device="cuda:0")
