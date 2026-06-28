"""
Activation functions for the transformer MLP.
"""

from __future__ import annotations

import math


def silu(x: float) -> float:
    """SiLU / Swish: x * sigmoid(x). Used in LLaMA-style MLPs."""
    if x < -500.0:
        return 0.0
    if x > 500.0:
        return x
    return x / (1.0 + math.exp(-x))


def silu_derivative(x: float) -> float:
    """Derivative of SiLU: sigmoid(x) * (1 + x * (1 - sigmoid(x)))."""
    if x < -500.0:
        return 0.0
    if x > 500.0:
        return 1.0
    sigmoid = 1.0 / (1.0 + math.exp(-x))
    return sigmoid * (1.0 + x * (1.0 - sigmoid))
