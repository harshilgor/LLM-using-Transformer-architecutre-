"""
Dense linear layer: y = W @ x + b
"""

from __future__ import annotations

import math
import random


class Linear:
    def __init__(
        self,
        in_features: int,
        out_features: int,
        init_scale: float | None = None,
        seed: int | None = None,
    ):
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be at least 1")

        self.in_features = in_features
        self.out_features = out_features

        if init_scale is None:
            init_scale = 1.0 / math.sqrt(in_features)

        rng = random.Random(seed)
        self.weights = [
            [rng.uniform(-init_scale, init_scale) for _ in range(in_features)]
            for _ in range(out_features)
        ]
        self.bias = [0.0 for _ in range(out_features)]

        self._grad_weights = [
            [0.0 for _ in range(in_features)] for _ in range(out_features)
        ]
        self._grad_bias = [0.0 for _ in range(out_features)]
        self._last_input: list[float] | None = None

    def forward(self, inputs: list[float]) -> list[float]:
        if len(inputs) != self.in_features:
            raise ValueError(
                f"Expected input length {self.in_features}, got {len(inputs)}"
            )

        outputs = []
        for j in range(self.out_features):
            total = self.bias[j]
            row = self.weights[j]
            for i, x_i in enumerate(inputs):
                total += row[i] * x_i
            outputs.append(total)

        self._last_input = list(inputs)
        return outputs

    def backward(self, grad_outputs: list[float]) -> list[float]:
        if self._last_input is None:
            raise RuntimeError("Call forward() before backward().")
        return self.backward_with_input(grad_outputs, self._last_input)

    def backward_with_input(
        self, grad_outputs: list[float], inputs: list[float]
    ) -> list[float]:
        if len(inputs) != self.in_features:
            raise ValueError(
                f"Expected input length {self.in_features}, got {len(inputs)}"
            )
        if len(grad_outputs) != self.out_features:
            raise ValueError(
                f"Expected grad length {self.out_features}, got {len(grad_outputs)}"
            )

        grad_inputs = [0.0 for _ in range(self.in_features)]
        for j, grad_out in enumerate(grad_outputs):
            self._grad_bias[j] += grad_out
            for i in range(self.in_features):
                self._grad_weights[j][i] += grad_out * inputs[i]
                grad_inputs[i] += grad_out * self.weights[j][i]
        return grad_inputs

    def zero_gradients(self) -> None:
        for j in range(self.out_features):
            for i in range(self.in_features):
                self._grad_weights[j][i] = 0.0
            self._grad_bias[j] = 0.0

    def scale_gradients(self, factor: float) -> None:
        for j in range(self.out_features):
            for i in range(self.in_features):
                self._grad_weights[j][i] *= factor
            self._grad_bias[j] *= factor

    def apply_gradients(self, learning_rate: float) -> None:
        for j in range(self.out_features):
            for i in range(self.in_features):
                self.weights[j][i] -= learning_rate * self._grad_weights[j][i]
            self.bias[j] -= learning_rate * self._grad_bias[j]

    def __repr__(self) -> str:
        return f"Linear({self.in_features} -> {self.out_features})"
