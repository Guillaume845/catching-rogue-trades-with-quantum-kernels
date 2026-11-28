"""Quantum kernels and variational clustering for weak-signal detection in trades."""

from .kernels import QuantumKernel, RBFKernel, zz_states
from .preprocessing import Preprocessor
from .synthetic_trades import FAMILIES, generate_trades

__all__ = ["QuantumKernel", "RBFKernel", "zz_states", "Preprocessor", "FAMILIES", "generate_trades"]
__version__ = "1.0.0"
