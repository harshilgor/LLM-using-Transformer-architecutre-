"""
Full decoder-only language model.

    token IDs -> embedding -> N transformer blocks -> RMSNorm -> LM head -> logits
"""

from __future__ import annotations

from config import EMBED_DIM, MLP_HIDDEN_DIM, NUM_HEADS, NUM_LAYERS
from embedding import TokenEmbedding
from lm_head import LMHead
from lm_loss import argmax_token, cross_entropy_gradient, next_token_loss
from rms_norm import RMSNorm
from rope import RoPECache
from text_tokenizer import GPT2_VOCAB_SIZE
from transformer_block import TransformerBlock


class LanguageModel:
    def __init__(
        self,
        vocab_size: int = GPT2_VOCAB_SIZE,
        embed_dim: int = EMBED_DIM,
        num_layers: int = NUM_LAYERS,
        num_heads: int = NUM_HEADS,
        mlp_hidden_dim: int = MLP_HIDDEN_DIM,
        seed: int | None = None,
    ):
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.mlp_hidden_dim = mlp_hidden_dim

        head_dim = embed_dim // num_heads
        self.rope_cache = RoPECache(head_dim=head_dim)
        self.embedding = TokenEmbedding(
            vocab_size=vocab_size, embed_dim=embed_dim, seed=seed
        )
        self.blocks = [
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_hidden_dim=mlp_hidden_dim,
                rope_cache=self.rope_cache,
                seed=None if seed is None else seed + 100 * (i + 1),
            )
            for i in range(num_layers)
        ]
        self.final_norm = RMSNorm(
            embed_dim, seed=None if seed is None else seed + 9000
        )
        self.lm_head = LMHead(
            embed_dim=embed_dim,
            vocab_size=vocab_size,
            seed=None if seed is None else seed + 9100,
        )

        self._cache: dict | None = None

    def forward(
        self,
        token_ids: list[int],
        start_pos: int = 0,
        causal: bool = True,
    ) -> list[list[float]]:
        """
        Returns logits for each position: [seq_len, vocab_size].
        """
        if len(token_ids) == 0:
            raise ValueError("token_ids must not be empty")

        hidden = self.embedding.forward(token_ids)
        for block in self.blocks:
            hidden = block.forward(hidden, start_pos=start_pos, causal=causal)

        final_norm_states: list[tuple[list[float], float]] = []
        lm_head_inputs: list[list[float]] = []
        for x in hidden:
            normed, normalized, rms = self.final_norm.forward_with_state(x)
            final_norm_states.append((normalized, rms))
            lm_head_inputs.append(normed)

        self._cache = {
            "lm_head_inputs": lm_head_inputs,
            "final_norm_states": final_norm_states,
        }
        return self.lm_head.forward_sequence(lm_head_inputs)

    def backward(self, grad_logits: list[list[float]]) -> None:
        """
        Backprop from logits to embeddings.

        grad_logits shape: [seq_len, vocab_size]
        """
        if self._cache is None:
            raise RuntimeError("Call forward() before backward().")

        seq_len = len(grad_logits)
        if seq_len == 0:
            raise ValueError("grad_logits must not be empty")
        if seq_len != len(self._cache["lm_head_inputs"]):
            raise ValueError("grad_logits length must match sequence length")

        grad_hidden: list[list[float]] = []
        for t in range(seq_len):
            if len(grad_logits[t]) != self.vocab_size:
                raise ValueError(
                    f"Expected vocab grad length {self.vocab_size}, "
                    f"got {len(grad_logits[t])}"
                )
            grad_normed = self.lm_head.backward_with_input(
                grad_logits[t], self._cache["lm_head_inputs"][t]
            )
            normalized, rms = self._cache["final_norm_states"][t]
            grad_hidden.append(
                self.final_norm.backward_with_state(grad_normed, normalized, rms)
            )

        for block in reversed(self.blocks):
            grad_hidden = block.backward(grad_hidden)

        self.embedding.backward(grad_hidden)

    def backward_from_targets(
        self,
        logits: list[list[float]],
        token_ids: list[int],
    ) -> float:
        """
        Backprop from averaged next-token cross-entropy loss.

        logits must come from the forward() call that populated the cache.
        """
        loss = next_token_loss(logits, token_ids)
        count = len(token_ids) - 1
        grad_logits = [[0.0 for _ in range(self.vocab_size)] for _ in logits]
        for i in range(count):
            grad = cross_entropy_gradient(logits[i], token_ids[i + 1])
            scale = 1.0 / count
            grad_logits[i] = [value * scale for value in grad]
        self.backward(grad_logits)
        return loss

    def predict_next_token_id(self, token_ids: list[int]) -> int:
        """Return the most likely next token after the given context."""
        logits = self.forward(token_ids, causal=True)
        return argmax_token(logits[-1])

    def train_step(self, token_ids: list[int], learning_rate: float) -> float:
        """One forward/backward/update on a single token sequence."""
        if len(token_ids) < 2:
            raise ValueError("token_ids must contain at least 2 tokens")

        self.zero_gradients()
        logits = self.forward(token_ids)
        loss = self.backward_from_targets(logits, token_ids)
        self.apply_gradients(learning_rate)
        return loss

    def zero_gradients(self) -> None:
        self.embedding.zero_gradients()
        for block in self.blocks:
            block.zero_gradients()
        self.final_norm.zero_gradients()
        self.lm_head.zero_gradients()

    def scale_gradients(self, factor: float) -> None:
        self.embedding.scale_gradients(factor)
        for block in self.blocks:
            block.scale_gradients(factor)
        self.final_norm.scale_gradients(factor)
        self.lm_head.scale_gradients(factor)

    def apply_gradients(self, learning_rate: float) -> None:
        self.embedding.apply_gradients(learning_rate)
        for block in self.blocks:
            block.apply_gradients(learning_rate)
        self.final_norm.apply_gradients(learning_rate)
        self.lm_head.apply_gradients(learning_rate)

    def __repr__(self) -> str:
        return (
            f"LanguageModel(vocab_size={self.vocab_size}, "
            f"embed_dim={self.embed_dim}, num_layers={self.num_layers})"
        )
