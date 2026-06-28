"""
PyTorch GPU language model (LLaMA-style).

Architecture matches the pure-Python stack:
    embed -> pre-norm transformer blocks (RoPE attention + SwiGLU) -> RMSNorm -> LM head
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import MAX_SEQ_LEN, RMS_NORM_EPS, ROPE_BASE
from text_tokenizer import GPT2_VOCAB_SIZE


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to Q/K tensors shaped [batch, heads, seq, head_dim]."""
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_out = (q * cos) + (_rotate_half(q) * sin)
    k_out = (k * cos) + (_rotate_half(k) * sin)
    return q_out, k_out


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = MAX_SEQ_LEN,
        base: float = ROPE_BASE,
    ):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = RMS_NORM_EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, max_seq_len: int = MAX_SEQ_LEN):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.o_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = self.rope(seq_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq_len, self.embed_dim)
        return self.o_proj(attn_out)


class SwiGLUMLP(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_hidden_dim: int,
        max_seq_len: int = MAX_SEQ_LEN,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(embed_dim)
        self.ffn_norm = RMSNorm(embed_dim)
        self.attention = CausalSelfAttention(embed_dim, num_heads, max_seq_len=max_seq_len)
        self.mlp = SwiGLUMLP(embed_dim, mlp_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attn_norm(x))
        x = x + self.mlp(self.ffn_norm(x))
        return x


class TorchLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = GPT2_VOCAB_SIZE,
        embed_dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        mlp_hidden_dim: int | None = None,
        max_seq_len: int = MAX_SEQ_LEN,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        if mlp_hidden_dim is None:
            mlp_hidden_dim = 4 * embed_dim

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_hidden_dim=mlp_hidden_dim,
                    max_seq_len=max_seq_len,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        token_ids : LongTensor [batch, seq_len]

        Returns
        -------
        logits : FloatTensor [batch, seq_len, vocab_size]
        """
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, seq_len]")
        if token_ids.shape[1] > self.max_seq_len:
            raise ValueError(f"seq_len exceeds max_seq_len={self.max_seq_len}")

        x = self.embedding(token_ids)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Greedy or temperature sampling for a batch size of 1."""
        if token_ids.ndim != 2 or token_ids.shape[0] != 1:
            raise ValueError("generate() expects input shape [1, seq_len]")

        generated = token_ids
        for _ in range(max_new_tokens):
            context = generated[:, -self.max_seq_len :]
            logits = self.forward(context)
            next_logits = logits[:, -1, :] / max(temperature, 1e-6)
            if temperature <= 0.0:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_id], dim=1)
        return generated

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def estimate_memory_gb(self, batch_size: int, seq_len: int) -> float:
        """Rough training memory estimate (weights + activations)."""
        params = self.parameter_count()
        bytes_per_param = 4  # fp32 weights; optimizer states add more
        activation_bytes = batch_size * seq_len * self.embed_dim * self.num_layers * 16
        return (params * bytes_per_param + activation_bytes) / (1024**3)


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Cross-entropy for next-token prediction.

    logits:  [batch, seq_len, vocab]
    targets: [batch, seq_len] — target token at each position
    """
    batch, seq_len, vocab = logits.shape
    return F.cross_entropy(
        logits.reshape(batch * seq_len, vocab),
        targets.reshape(batch * seq_len),
    )
