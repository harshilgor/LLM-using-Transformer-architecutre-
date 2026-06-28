"""
Token embedding layer — maps GPT-2 token IDs to dense vectors.

Each token ID selects one row from an embedding table:
    [vocab_size, embed_dim]  ->  in this project: [50257, 1024]
"""

from __future__ import annotations

import random

from text_tokenizer import GPT2_VOCAB_SIZE

EMBED_DIM = 1024
DEFAULT_INIT_SCALE = 0.02


class TokenEmbedding:
    """
    Learnable token embedding lookup table.

    Rows are initialized lazily on first use so startup stays fast with
    GPT-2's 50k vocabulary. Every token ID from 0 .. vocab_size-1 is valid.
    """

    def __init__(
        self,
        vocab_size: int = GPT2_VOCAB_SIZE,
        embed_dim: int = EMBED_DIM,
        init_scale: float = DEFAULT_INIT_SCALE,
        seed: int | None = None,
    ):
        if vocab_size < 1:
            raise ValueError("vocab_size must be at least 1")
        if embed_dim < 1:
            raise ValueError("embed_dim must be at least 1")

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.init_scale = init_scale
        self._seed = seed

        self._weights: list[list[float] | None] = [None] * vocab_size
        self._grad_weights: list[list[float] | None] = [None] * vocab_size

        self._last_token_ids: list[int] | None = None

    @property
    def parameter_count(self) -> int:
        return self.vocab_size * self.embed_dim

    @property
    def initialized_row_count(self) -> int:
        return sum(1 for row in self._weights if row is not None)

    def _init_row(self, token_id: int) -> list[float]:
        rng = random.Random(self._seed + token_id if self._seed is not None else None)
        scale = self.init_scale
        return [rng.uniform(-scale, scale) for _ in range(self.embed_dim)]

    def _get_weight_row(self, token_id: int) -> list[float]:
        if token_id < 0 or token_id >= self.vocab_size:
            raise ValueError(
                f"token_id {token_id} out of range [0, {self.vocab_size - 1}]"
            )

        row = self._weights[token_id]
        if row is None:
            row = self._init_row(token_id)
            self._weights[token_id] = row
        return row

    def _get_grad_row(self, token_id: int) -> list[float]:
        row = self._grad_weights[token_id]
        if row is None:
            row = [0.0 for _ in range(self.embed_dim)]
            self._grad_weights[token_id] = row
        return row

    def forward(self, token_ids: list[int]) -> list[list[float]]:
        """
        Look up one embedding vector per token ID.

        Returns
        -------
        list[list[float]]
            Shape: [sequence_length, embed_dim]
        """
        if len(token_ids) == 0:
            raise ValueError("token_ids must not be empty")

        outputs = [list(self._get_weight_row(token_id)) for token_id in token_ids]
        self._last_token_ids = list(token_ids)
        return outputs

    def backward(self, grad_outputs: list[list[float]]) -> None:
        """
        Accumulate gradients into embedding rows used in the last forward pass.

        grad_outputs shape: [sequence_length, embed_dim]
        """
        if self._last_token_ids is None:
            raise RuntimeError("Call forward() before backward().")
        if len(grad_outputs) != len(self._last_token_ids):
            raise ValueError(
                "grad_outputs length must match number of tokens in last forward pass"
            )

        for token_id, grad_vec in zip(self._last_token_ids, grad_outputs):
            grad_row = self._get_grad_row(token_id)
            for i in range(self.embed_dim):
                grad_row[i] += grad_vec[i]

    def zero_gradients(self) -> None:
        for token_id in range(self.vocab_size):
            if self._grad_weights[token_id] is not None:
                self._grad_weights[token_id] = [
                    0.0 for _ in range(self.embed_dim)
                ]

    def scale_gradients(self, factor: float) -> None:
        for token_id in range(self.vocab_size):
            grad_row = self._grad_weights[token_id]
            if grad_row is None:
                continue
            for i in range(self.embed_dim):
                grad_row[i] *= factor

    def apply_gradients(self, learning_rate: float) -> None:
        for token_id in range(self.vocab_size):
            grad_row = self._grad_weights[token_id]
            weight_row = self._weights[token_id]
            if grad_row is None or weight_row is None:
                continue
            for i in range(self.embed_dim):
                weight_row[i] -= learning_rate * grad_row[i]

    def get_vector(self, token_id: int) -> list[float]:
        """Return the embedding vector for a single token ID."""
        return list(self._get_weight_row(token_id))

    def __repr__(self) -> str:
        return (
            f"TokenEmbedding(vocab_size={self.vocab_size}, "
            f"embed_dim={self.embed_dim}, "
            f"initialized_rows={self.initialized_row_count})"
        )
