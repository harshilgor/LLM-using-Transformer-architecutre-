"""
Cross-entropy loss for next-token language modeling.
"""

from __future__ import annotations

import math


def softmax(logits: list[float]) -> list[float]:
    max_logit = max(logits)
    exps = [math.exp(logit - max_logit) for logit in logits]
    total = sum(exps)
    return [value / total for value in exps]


def cross_entropy(logits: list[float], target_id: int) -> float:
    """Negative log-likelihood for one target token ID."""
    if target_id < 0 or target_id >= len(logits):
        raise ValueError("target_id out of range for logits")

    probs = softmax(logits)
    prob = max(probs[target_id], 1e-12)
    return -math.log(prob)


def cross_entropy_gradient(logits: list[float], target_id: int) -> list[float]:
    """
    Gradient of cross-entropy w.r.t. logits.

    For softmax + NLL: grad_i = prob_i - 1 if i == target else prob_i
    """
    probs = softmax(logits)
    grad = list(probs)
    grad[target_id] -= 1.0
    return grad


def next_token_loss(
    logits_sequence: list[list[float]], token_ids: list[int]
) -> float:
    """
    Average next-token loss over a sequence.

    logits at position i predict token_ids[i + 1].
    """
    if len(token_ids) < 2:
        raise ValueError("need at least 2 tokens for next-token loss")
    if len(logits_sequence) != len(token_ids):
        raise ValueError("logits sequence length must match token_ids length")

    total = 0.0
    count = 0
    for i in range(len(token_ids) - 1):
        total += cross_entropy(logits_sequence[i], token_ids[i + 1])
        count += 1
    return total / count


def argmax_token(logits: list[float]) -> int:
    best_id = 0
    best_value = logits[0]
    for i in range(1, len(logits)):
        if logits[i] > best_value:
            best_value = logits[i]
            best_id = i
    return best_id


def top_k_tokens(logits: list[float], k: int = 5) -> list[tuple[int, float]]:
    indexed = list(enumerate(logits))
    indexed.sort(key=lambda item: item[1], reverse=True)
    return indexed[:k]
