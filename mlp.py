"""
SwiGLU feedforward network (LLaMA-style MLP).

    gate = W_gate(x)
    up   = W_up(x)
    hidden = silu(gate) * up
    out  = W_down(hidden)
"""

from __future__ import annotations

from activations import silu, silu_derivative
from config import EMBED_DIM, MLP_HIDDEN_DIM
from linear import Linear


class SwiGLUMLP:
    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = MLP_HIDDEN_DIM,
        seed: int | None = None,
    ):
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        base = seed
        self.gate_proj = Linear(embed_dim, hidden_dim, seed=base)
        self.up_proj = Linear(embed_dim, hidden_dim, seed=None if base is None else base + 1)
        self.down_proj = Linear(hidden_dim, embed_dim, seed=None if base is None else base + 2)

        self._last_gate: list[float] | None = None
        self._last_up: list[float] | None = None

    def forward(self, inputs: list[float]) -> list[float]:
        outputs, gate, up = self.forward_with_state(inputs)
        self._last_gate = gate
        self._last_up = up
        return outputs

    def forward_with_state(
        self, inputs: list[float]
    ) -> tuple[list[float], list[float], list[float]]:
        gate = self.gate_proj.forward(inputs)
        up = self.up_proj.forward(inputs)
        hidden = [silu(g) * u for g, u in zip(gate, up)]
        return self.down_proj.forward(hidden), gate, up

    def backward(self, grad_outputs: list[float]) -> list[float]:
        """
        Backprop through down_proj, silu(gate) * up, and gate/up projections.

        Returns gradient w.r.t. the forward-pass input vector.
        """
        if self._last_gate is None or self._last_up is None:
            raise RuntimeError("Call forward() before backward().")
        if self.gate_proj._last_input is None:
            raise RuntimeError("Call forward() before backward().")
        return self.backward_with_state(
            grad_outputs,
            self.gate_proj._last_input,
            self._last_gate,
            self._last_up,
        )

    def backward_with_state(
        self,
        grad_outputs: list[float],
        inputs: list[float],
        gate: list[float],
        up: list[float],
    ) -> list[float]:
        if len(grad_outputs) != self.embed_dim:
            raise ValueError(
                f"Expected grad length {self.embed_dim}, got {len(grad_outputs)}"
            )

        hidden = [silu(g) * u for g, u in zip(gate, up)]
        grad_hidden = self.down_proj.backward_with_input(grad_outputs, hidden)

        grad_gate = [
            grad_h * u * silu_derivative(g)
            for grad_h, g, u in zip(grad_hidden, gate, up)
        ]
        grad_up = [
            grad_h * silu(g)
            for grad_h, g in zip(grad_hidden, gate)
        ]

        grad_from_gate = self.gate_proj.backward_with_input(grad_gate, inputs)
        grad_from_up = self.up_proj.backward_with_input(grad_up, inputs)
        return [a + b for a, b in zip(grad_from_gate, grad_from_up)]

    def zero_gradients(self) -> None:
        self.gate_proj.zero_gradients()
        self.up_proj.zero_gradients()
        self.down_proj.zero_gradients()

    def scale_gradients(self, factor: float) -> None:
        self.gate_proj.scale_gradients(factor)
        self.up_proj.scale_gradients(factor)
        self.down_proj.scale_gradients(factor)

    def apply_gradients(self, learning_rate: float) -> None:
        self.gate_proj.apply_gradients(learning_rate)
        self.up_proj.apply_gradients(learning_rate)
        self.down_proj.apply_gradients(learning_rate)

    def __repr__(self) -> str:
        return (
            f"SwiGLUMLP({self.embed_dim} -> {self.hidden_dim} -> {self.embed_dim})"
        )
