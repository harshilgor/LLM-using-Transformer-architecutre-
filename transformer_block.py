"""
One transformer decoder block (LLaMA-style pre-norm).

    x = x + Attention(RMSNorm(x))   # RoPE inside attention
    x = x + MLP(RMSNorm(x))         # SwiGLU MLP
"""

from __future__ import annotations

from attention import MultiHeadSelfAttention
from config import EMBED_DIM, MLP_HIDDEN_DIM, NUM_HEADS
from mlp import SwiGLUMLP
from rms_norm import RMSNorm
from rope import RoPECache


def _add_vectors(a: list[float], b: list[float]) -> list[float]:
    return [x + y for x, y in zip(a, b)]


class TransformerBlock:
    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        num_heads: int = NUM_HEADS,
        mlp_hidden_dim: int = MLP_HIDDEN_DIM,
        rope_cache: RoPECache | None = None,
        seed: int | None = None,
    ):
        self.embed_dim = embed_dim
        self.rope_cache = rope_cache

        base = seed
        self.attn_norm = RMSNorm(embed_dim, seed=base)
        self.ffn_norm = RMSNorm(embed_dim, seed=None if base is None else base + 10)
        self.attention = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            rope_cache=rope_cache,
            seed=None if base is None else base + 20,
        )
        self.mlp = SwiGLUMLP(
            embed_dim=embed_dim,
            hidden_dim=mlp_hidden_dim,
            seed=None if base is None else base + 30,
        )

        self._cache: dict | None = None

    def forward(
        self,
        hidden_states: list[list[float]],
        start_pos: int = 0,
        causal: bool = True,
    ) -> list[list[float]]:
        """
        Parameters
        ----------
        hidden_states : list[list[float]]
            Shape [seq_len, embed_dim]
        """
        if len(hidden_states) == 0:
            raise ValueError("hidden_states must not be empty")

        attn_norm_states: list[tuple[list[float], float]] = []
        normed_for_attn: list[list[float]] = []
        for x in hidden_states:
            normed, normalized, rms = self.attn_norm.forward_with_state(x)
            attn_norm_states.append((normalized, rms))
            normed_for_attn.append(normed)

        attn_out = self.attention.forward(
            normed_for_attn, start_pos=start_pos, causal=causal
        )
        hidden_after_attn = [
            _add_vectors(x, delta) for x, delta in zip(hidden_states, attn_out)
        ]

        ffn_norm_states: list[tuple[list[float], float]] = []
        mlp_states: list[tuple[list[float], list[float], list[float]]] = []
        mlp_out: list[list[float]] = []
        for x in hidden_after_attn:
            normed, normalized, rms = self.ffn_norm.forward_with_state(x)
            ffn_norm_states.append((normalized, rms))
            out, gate, up = self.mlp.forward_with_state(normed)
            mlp_states.append((normed, gate, up))
            mlp_out.append(out)

        hidden_states = [
            _add_vectors(x, delta) for x, delta in zip(hidden_after_attn, mlp_out)
        ]

        self._cache = {
            "attn_norm_states": attn_norm_states,
            "ffn_norm_states": ffn_norm_states,
            "mlp_states": mlp_states,
        }
        return hidden_states

    def backward(
        self, grad_outputs: list[list[float]]
    ) -> list[list[float]]:
        if self._cache is None:
            raise RuntimeError("Call forward() before backward().")

        seq_len = len(grad_outputs)
        if seq_len == 0:
            raise ValueError("grad_outputs must not be empty")
        if seq_len != len(self._cache["mlp_states"]):
            raise ValueError("grad_outputs length must match sequence length")

        grad_after_attn = [list(grad) for grad in grad_outputs]

        for t in range(seq_len):
            mlp_inputs, gate, up = self._cache["mlp_states"][t]
            grad_normed_mlp = self.mlp.backward_with_state(
                grad_outputs[t], mlp_inputs, gate, up
            )
            normalized, rms = self._cache["ffn_norm_states"][t]
            grad_branch = self.ffn_norm.backward_with_state(
                grad_normed_mlp, normalized, rms
            )
            grad_after_attn[t] = _add_vectors(grad_after_attn[t], grad_branch)

        grad_normed_attn = self.attention.backward(grad_after_attn)

        grad_input = [list(grad) for grad in grad_after_attn]
        for t in range(seq_len):
            normalized, rms = self._cache["attn_norm_states"][t]
            grad_branch = self.attn_norm.backward_with_state(
                grad_normed_attn[t], normalized, rms
            )
            grad_input[t] = _add_vectors(grad_input[t], grad_branch)

        return grad_input

    def zero_gradients(self) -> None:
        self.attn_norm.zero_gradients()
        self.ffn_norm.zero_gradients()
        self.attention.q_proj.zero_gradients()
        self.attention.k_proj.zero_gradients()
        self.attention.v_proj.zero_gradients()
        self.attention.o_proj.zero_gradients()
        self.mlp.zero_gradients()

    def scale_gradients(self, factor: float) -> None:
        self.attn_norm.scale_gradients(factor)
        self.ffn_norm.scale_gradients(factor)
        self.attention.q_proj.scale_gradients(factor)
        self.attention.k_proj.scale_gradients(factor)
        self.attention.v_proj.scale_gradients(factor)
        self.attention.o_proj.scale_gradients(factor)
        self.mlp.scale_gradients(factor)

    def apply_gradients(self, learning_rate: float) -> None:
        self.attn_norm.apply_gradients(learning_rate)
        self.ffn_norm.apply_gradients(learning_rate)
        self.attention.q_proj.apply_gradients(learning_rate)
        self.attention.k_proj.apply_gradients(learning_rate)
        self.attention.v_proj.apply_gradients(learning_rate)
        self.attention.o_proj.apply_gradients(learning_rate)
        self.mlp.apply_gradients(learning_rate)

    def __repr__(self) -> str:
        return (
            f"TransformerBlock(embed_dim={self.embed_dim}, "
            f"attention={self.attention}, mlp={self.mlp})"
        )
