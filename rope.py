"""
Rotary Position Embeddings (RoPE).

Rotates Query and Key vectors in attention based on token position.
Used by LLaMA, Mistral, Qwen, DeepSeek, and other modern LLMs.
"""

from __future__ import annotations

import math

from config import HEAD_DIM, MAX_SEQ_LEN, ROPE_BASE


def _rotate_half(vector: list[float]) -> list[float]:
    half = len(vector) // 2
    left = vector[:half]
    right = vector[half:]
    return [-right[i] for i in range(len(right))] + left


def apply_rope(vector: list[float], cos: list[float], sin: list[float]) -> list[float]:
    """Apply RoPE rotation to one head vector."""
    if len(vector) != len(cos) or len(vector) != len(sin):
        raise ValueError("vector, cos, and sin must have the same length")

    rotated = _rotate_half(vector)
    return [vector[i] * cos[i] + rotated[i] * sin[i] for i in range(len(vector))]


def _rotate_half_backward(grad_rotated: list[float]) -> list[float]:
    half = len(grad_rotated) // 2
    grad_input = [0.0 for _ in range(len(grad_rotated))]
    for i in range(half):
        grad_input[half + i] += -grad_rotated[i]
        grad_input[i] += grad_rotated[half + i]
    return grad_input


def apply_rope_backward(
    grad_output: list[float], cos: list[float], sin: list[float]
) -> list[float]:
    """Backward through RoPE rotation."""
    term1 = [grad_output[i] * cos[i] for i in range(len(grad_output))]
    sin_branch = [grad_output[i] * sin[i] for i in range(len(grad_output))]
    term2 = _rotate_half_backward(sin_branch)
    return [term1[i] + term2[i] for i in range(len(grad_output))]


class RoPECache:
    """
    Precomputed cos/sin tables for positions 0 .. max_seq_len-1.

    Each row has length head_dim and is aligned with the LLaMA-style rotate_half formulation.
    """

    def __init__(
        self,
        head_dim: int = HEAD_DIM,
        max_seq_len: int = MAX_SEQ_LEN,
        base: float = ROPE_BASE,
    ):
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.cos, self.sin = self._build_cache()

    def _build_cache(self) -> tuple[list[list[float]], list[list[float]]]:
        half_dim = self.head_dim // 2
        inv_freq = [
            1.0 / (self.base ** (2 * i / self.head_dim)) for i in range(half_dim)
        ]

        cos_cache: list[list[float]] = []
        sin_cache: list[list[float]] = []

        for pos in range(self.max_seq_len):
            cos_row: list[float] = []
            sin_row: list[float] = []
            for freq in inv_freq:
                angle = pos * freq
                cos_row.append(math.cos(angle))
                sin_row.append(math.sin(angle))

            cos_full: list[float] = []
            sin_full: list[float] = []
            for c, s in zip(cos_row, sin_row):
                cos_full.extend([c, c])
                sin_full.extend([s, s])

            cos_cache.append(cos_full)
            sin_cache.append(sin_full)

        return cos_cache, sin_cache

    def apply(self, vector: list[float], position: int) -> list[float]:
        if position < 0 or position >= self.max_seq_len:
            raise ValueError(
                f"position {position} out of range [0, {self.max_seq_len - 1}]"
            )
        return apply_rope(vector, self.cos[position], self.sin[position])

    def apply_to_sequence(
        self, vectors: list[list[float]], start_pos: int = 0
    ) -> list[list[float]]:
        """
        Apply RoPE to a sequence of head vectors.

        vectors: [seq_len, head_dim]
        """
        outputs: list[list[float]] = []
        for offset, vec in enumerate(vectors):
            pos = start_pos + offset
            outputs.append(self.apply(vec, pos))
        return outputs

    def __repr__(self) -> str:
        return (
            f"RoPECache(head_dim={self.head_dim}, "
            f"max_seq_len={self.max_seq_len}, base={self.base})"
        )
