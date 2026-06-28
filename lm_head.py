"""
Language model head — maps hidden states to vocabulary logits.
"""

from __future__ import annotations

from config import EMBED_DIM
from linear import Linear
from text_tokenizer import GPT2_VOCAB_SIZE


class LMHead:
    """
    Projects transformer hidden states to next-token logits.

    hidden [embed_dim] -> logits [vocab_size]
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        vocab_size: int = GPT2_VOCAB_SIZE,
        seed: int | None = None,
    ):
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.proj = Linear(embed_dim, vocab_size, seed=seed)

    def forward(self, hidden: list[float]) -> list[float]:
        return self.proj.forward(hidden)

    def forward_sequence(self, hidden_states: list[list[float]]) -> list[list[float]]:
        return [self.forward(hidden) for hidden in hidden_states]

    def backward(self, grad_logits: list[float]) -> list[float]:
        return self.proj.backward(grad_logits)

    def backward_with_input(
        self, grad_logits: list[float], hidden: list[float]
    ) -> list[float]:
        return self.proj.backward_with_input(grad_logits, hidden)

    def zero_gradients(self) -> None:
        self.proj.zero_gradients()

    def scale_gradients(self, factor: float) -> None:
        self.proj.scale_gradients(factor)

    def apply_gradients(self, learning_rate: float) -> None:
        self.proj.apply_gradients(learning_rate)

    def __repr__(self) -> str:
        return f"LMHead({self.embed_dim} -> {self.vocab_size})"
