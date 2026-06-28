"""
Root Mean Square Layer Normalization (RMSNorm).

Used by LLaMA/Mistral instead of standard LayerNorm.
Normalizes by RMS and applies a learned scale per dimension.
"""

from __future__ import annotations

import math

from config import RMS_NORM_EPS


class RMSNorm:
    def __init__(self, dim: int, eps: float = RMS_NORM_EPS, seed: int | None = None):
        if dim < 1:
            raise ValueError("dim must be at least 1")

        self.dim = dim
        self.eps = eps

        if seed is not None:
            import random

            rng = random.Random(seed)
            self.weight = [rng.uniform(0.9, 1.1) for _ in range(dim)]
        else:
            self.weight = [1.0 for _ in range(dim)]

        self._grad_weight = [0.0 for _ in range(dim)]
        self._last_input: list[float] | None = None
        self._last_normalized: list[float] | None = None
        self._last_rms: float | None = None

    def forward(self, inputs: list[float]) -> list[float]:
        outputs, normalized, rms = self.forward_with_state(inputs)
        self._last_input = list(inputs)
        self._last_normalized = normalized
        self._last_rms = rms
        return outputs

    def forward_with_state(
        self, inputs: list[float]
    ) -> tuple[list[float], list[float], float]:
        if len(inputs) != self.dim:
            raise ValueError(f"Expected input length {self.dim}, got {len(inputs)}")

        mean_sq = sum(x * x for x in inputs) / self.dim
        rms = math.sqrt(mean_sq + self.eps)
        normalized = [x / rms for x in inputs]
        outputs = [normalized[i] * self.weight[i] for i in range(self.dim)]
        return outputs, normalized, rms

    def backward(self, grad_outputs: list[float]) -> list[float]:
        """
        Backprop through y_i = weight_i * x_i / rms.

        Returns gradient w.r.t. the forward-pass input vector.
        """
        if (
            self._last_normalized is None
            or self._last_rms is None
        ):
            raise RuntimeError("Call forward() before backward().")
        return self.backward_with_state(
            grad_outputs, self._last_normalized, self._last_rms
        )

    def backward_with_state(
        self,
        grad_outputs: list[float],
        normalized: list[float],
        rms: float,
    ) -> list[float]:
        if len(grad_outputs) != self.dim:
            raise ValueError(
                f"Expected grad length {self.dim}, got {len(grad_outputs)}"
            )

        grad_normalized = [
            grad_outputs[i] * self.weight[i] for i in range(self.dim)
        ]

        for i in range(self.dim):
            self._grad_weight[i] += grad_outputs[i] * normalized[i]

        mean_dot = (
            sum(g * n for g, n in zip(grad_normalized, normalized)) / self.dim
        )
        inv_rms = 1.0 / rms
        return [
            (grad_normalized[i] - normalized[i] * mean_dot) * inv_rms
            for i in range(self.dim)
        ]

    def zero_gradients(self) -> None:
        self._grad_weight = [0.0 for _ in range(self.dim)]

    def scale_gradients(self, factor: float) -> None:
        for i in range(self.dim):
            self._grad_weight[i] *= factor

    def apply_gradients(self, learning_rate: float) -> None:
        for i in range(self.dim):
            self.weight[i] -= learning_rate * self._grad_weight[i]

    def __repr__(self) -> str:
        return f"RMSNorm(dim={self.dim})"
