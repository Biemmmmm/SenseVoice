"""CPU-only compatibility subset required by FunASR.

This is intentionally not a general replacement for TorchAudio. The upstream
project stopped publishing releases compatible with the pinned Torch version,
while FunASR still imports a small subset of its API.
"""

from . import compliance, functional, transforms
from ._io import load

__all__ = ["compliance", "functional", "load", "transforms"]
__version__ = "sensevoice-compat-1"
