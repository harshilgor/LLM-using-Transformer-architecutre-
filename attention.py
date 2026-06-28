"""
Multi-head self-attention with Rotary Position Embeddings (RoPE).

Causal masking is enabled by default for decoder-style language modeling.
"""

from __future__ import annotations

import math

from config import EMBED_DIM, HEAD_DIM, NUM_HEADS
from linear import Linear
from rope import RoPECache, apply_rope_backward


def _softmax(values: list[float]) -> list[float]:
    max_val = max(values)
    exps = [math.exp(v - max_val) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def _softmax_backward(
    probabilities: list[float], grad_probabilities: list[float]
) -> list[float]:
    dot = sum(p * gp for p, gp in zip(probabilities, grad_probabilities))
    return [p * (gp - dot) for p, gp in zip(probabilities, grad_probabilities)]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _zeros(size: int) -> list[float]:
    return [0.0 for _ in range(size)]


def _add_inplace(target: list[float], source: list[float]) -> None:
    for i, value in enumerate(source):
        target[i] += value


def _split_heads(vector: list[float], num_heads: int, head_dim: int) -> list[list[float]]:
    if len(vector) != num_heads * head_dim:
        raise ValueError("vector length must equal num_heads * head_dim")
    return [
        vector[h * head_dim : (h + 1) * head_dim] for h in range(num_heads)
    ]


def _merge_heads(heads: list[list[float]]) -> list[float]:
    merged: list[float] = []
    for head in heads:
        merged.extend(head)
    return merged


def _attention_head_forward(
    queries: list[list[float]],
    keys: list[list[float]],
    values: list[list[float]],
    scale: float,
    causal: bool,
) -> tuple[list[list[float]], list[list[float]]]:
    seq_len = len(queries)
    outputs: list[list[float]] = []
    weights_per_position: list[list[float]] = []

    for i in range(seq_len):
        scores: list[float] = []
        for j in range(seq_len):
            if causal and j > i:
                scores.append(float("-inf"))
            else:
                scores.append(_dot(queries[i], keys[j]) * scale)

        weights = _softmax(scores)
        weights_per_position.append(weights)

        head_dim = len(queries[0])
        out_vec = _zeros(head_dim)
        for j, weight in enumerate(weights):
            if weight == 0.0:
                continue
            for d in range(head_dim):
                out_vec[d] += weight * values[j][d]
        outputs.append(out_vec)

    return outputs, weights_per_position


def _attention_head_backward(
    grad_outputs: list[list[float]],
    queries: list[list[float]],
    keys: list[list[float]],
    values: list[list[float]],
    weights_per_position: list[list[float]],
    scale: float,
    causal: bool,
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    seq_len = len(queries)
    head_dim = len(queries[0])

    grad_queries = [_zeros(head_dim) for _ in range(seq_len)]
    grad_keys = [_zeros(head_dim) for _ in range(seq_len)]
    grad_values = [_zeros(head_dim) for _ in range(seq_len)]

    for i in range(seq_len):
        weights = weights_per_position[i]
        grad_weights = _zeros(seq_len)

        for j in range(seq_len):
            if causal and j > i:
                continue
            weight = weights[j]
            for d in range(head_dim):
                grad_values[j][d] += weight * grad_outputs[i][d]
            grad_weights[j] = _dot(grad_outputs[i], values[j])

        grad_scores = _softmax_backward(weights, grad_weights)

        for j in range(seq_len):
            if causal and j > i:
                continue
            grad_score = grad_scores[j] * scale
            for d in range(head_dim):
                grad_queries[i][d] += grad_score * keys[j][d]
                grad_keys[j][d] += grad_score * queries[i][d]

    return grad_queries, grad_keys, grad_values


class MultiHeadSelfAttention:
    """
    Causal multi-head self-attention with RoPE applied to Q and K.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        num_heads: int = NUM_HEADS,
        rope_cache: RoPECache | None = None,
        seed: int | None = None,
    ):
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.rope = rope_cache or RoPECache(head_dim=self.head_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = Linear(embed_dim, embed_dim, seed=None if seed is None else seed)
        self.k_proj = Linear(embed_dim, embed_dim, seed=None if seed is None else seed + 1)
        self.v_proj = Linear(embed_dim, embed_dim, seed=None if seed is None else seed + 2)
        self.o_proj = Linear(embed_dim, embed_dim, seed=None if seed is None else seed + 3)

        self._cache: dict | None = None

    def forward(
        self,
        hidden_states: list[list[float]],
        start_pos: int = 0,
        causal: bool = True,
    ) -> list[list[float]]:
        if len(hidden_states) == 0:
            raise ValueError("hidden_states must not be empty")

        seq_len = len(hidden_states)
        if start_pos + seq_len > self.rope.max_seq_len:
            raise ValueError("sequence exceeds RoPE max_seq_len")

        q_pre_rope: list[list[float]] = []
        k_pre_rope: list[list[float]] = []
        v_heads_per_pos: list[list[list[float]]] = []
        q_post_rope: list[list[list[float]]] = []
        k_post_rope: list[list[list[float]]] = []
        merged_heads_per_pos: list[list[float]] = []

        head_weights: list[list[list[float]]] = [
            [[] for _ in range(seq_len)] for _ in range(self.num_heads)
        ]
        head_queries: list[list[list[float]]] = [
            [[] for _ in range(seq_len)] for _ in range(self.num_heads)
        ]
        head_keys: list[list[list[float]]] = [
            [[] for _ in range(seq_len)] for _ in range(self.num_heads)
        ]
        head_values: list[list[list[float]]] = [
            [[] for _ in range(seq_len)] for _ in range(self.num_heads)
        ]

        for pos_offset, x in enumerate(hidden_states):
            q = self.q_proj.forward(x)
            k = self.k_proj.forward(x)
            v = self.v_proj.forward(x)

            q_heads_pre = _split_heads(q, self.num_heads, self.head_dim)
            k_heads_pre = _split_heads(k, self.num_heads, self.head_dim)
            v_heads = _split_heads(v, self.num_heads, self.head_dim)

            position = start_pos + pos_offset
            q_heads_post = [
                self.rope.apply(head, position) for head in q_heads_pre
            ]
            k_heads_post = [
                self.rope.apply(head, position) for head in k_heads_pre
            ]

            q_pre_rope.append(q)
            k_pre_rope.append(k)
            v_heads_per_pos.append(v_heads)
            q_post_rope.append(q_heads_post)
            k_post_rope.append(k_heads_post)

            for h in range(self.num_heads):
                head_queries[h][pos_offset] = q_heads_post[h]
                head_keys[h][pos_offset] = k_heads_post[h]
                head_values[h][pos_offset] = v_heads[h]

        head_outputs: list[list[list[float]]] = [
            [[] for _ in range(seq_len)] for _ in range(self.num_heads)
        ]

        for h in range(self.num_heads):
            outputs, weights = _attention_head_forward(
                head_queries[h],
                head_keys[h],
                head_values[h],
                scale=self.scale,
                causal=causal,
            )
            head_weights[h] = weights
            for t in range(seq_len):
                head_outputs[h][t] = outputs[t]

        outputs: list[list[float]] = []
        for t in range(seq_len):
            merged = _merge_heads([head_outputs[h][t] for h in range(self.num_heads)])
            merged_heads_per_pos.append(merged)
            outputs.append(self.o_proj.forward(merged))

        self._cache = {
            "hidden_states": [list(x) for x in hidden_states],
            "start_pos": start_pos,
            "causal": causal,
            "q_pre_rope": q_pre_rope,
            "k_pre_rope": k_pre_rope,
            "v_heads_per_pos": v_heads_per_pos,
            "merged_heads_per_pos": merged_heads_per_pos,
            "head_queries": head_queries,
            "head_keys": head_keys,
            "head_values": head_values,
            "head_weights": head_weights,
        }
        return outputs

    def backward(self, grad_outputs: list[list[float]]) -> list[list[float]]:
        if self._cache is None:
            raise RuntimeError("Call forward() before backward().")

        cache = self._cache
        hidden_states = cache["hidden_states"]
        seq_len = len(hidden_states)
        if len(grad_outputs) != seq_len:
            raise ValueError("grad_outputs length must match sequence length")

        grad_hidden = [_zeros(self.embed_dim) for _ in range(seq_len)]

        grad_q_pre = [_zeros(self.embed_dim) for _ in range(seq_len)]
        grad_k_pre = [_zeros(self.embed_dim) for _ in range(seq_len)]
        grad_v = [_zeros(self.embed_dim) for _ in range(seq_len)]

        for t in range(seq_len):
            grad_merged = self.o_proj.backward_with_input(
                grad_outputs[t], cache["merged_heads_per_pos"][t]
            )
            grad_heads = _split_heads(grad_merged, self.num_heads, self.head_dim)

            for h in range(self.num_heads):
                grad_head_out = [_zeros(self.head_dim) for _ in range(seq_len)]
                grad_head_out[t] = grad_heads[h]

                gq, gk, gv = _attention_head_backward(
                    grad_head_out,
                    cache["head_queries"][h],
                    cache["head_keys"][h],
                    cache["head_values"][h],
                    cache["head_weights"][h],
                    scale=self.scale,
                    causal=cache["causal"],
                )

                for i in range(seq_len):
                    position = cache["start_pos"] + i
                    cos = self.rope.cos[position]
                    sin = self.rope.sin[position]
                    gq_pre = apply_rope_backward(gq[i], cos, sin)
                    head_grad_q = _zeros(self.embed_dim)
                    start = h * self.head_dim
                    for d in range(self.head_dim):
                        head_grad_q[start + d] = gq_pre[d]
                    _add_inplace(grad_q_pre[i], head_grad_q)

                for j in range(seq_len):
                    position = cache["start_pos"] + j
                    cos = self.rope.cos[position]
                    sin = self.rope.sin[position]
                    gk_pre = apply_rope_backward(gk[j], cos, sin)
                    head_grad_k = _zeros(self.embed_dim)
                    start = h * self.head_dim
                    for d in range(self.head_dim):
                        head_grad_k[start + d] = gk_pre[d]
                    _add_inplace(grad_k_pre[j], head_grad_k)

                for j in range(seq_len):
                    head_grad_v = _zeros(self.embed_dim)
                    start = h * self.head_dim
                    for d in range(self.head_dim):
                        head_grad_v[start + d] = gv[j][d]
                    _add_inplace(grad_v[j], head_grad_v)

        for t in range(seq_len):
            x = hidden_states[t]
            _add_inplace(grad_hidden[t], self.q_proj.backward_with_input(grad_q_pre[t], x))
            _add_inplace(grad_hidden[t], self.k_proj.backward_with_input(grad_k_pre[t], x))
            _add_inplace(grad_hidden[t], self.v_proj.backward_with_input(grad_v[t], x))

        return grad_hidden

    def zero_gradients(self) -> None:
        self.q_proj.zero_gradients()
        self.k_proj.zero_gradients()
        self.v_proj.zero_gradients()
        self.o_proj.zero_gradients()

    def scale_gradients(self, factor: float) -> None:
        self.q_proj.scale_gradients(factor)
        self.k_proj.scale_gradients(factor)
        self.v_proj.scale_gradients(factor)
        self.o_proj.scale_gradients(factor)

    def apply_gradients(self, learning_rate: float) -> None:
        self.q_proj.apply_gradients(learning_rate)
        self.k_proj.apply_gradients(learning_rate)
        self.v_proj.apply_gradients(learning_rate)
        self.o_proj.apply_gradients(learning_rate)

    def __repr__(self) -> str:
        return (
            f"MultiHeadSelfAttention(embed_dim={self.embed_dim}, "
            f"num_heads={self.num_heads}, head_dim={self.head_dim})"
        )
