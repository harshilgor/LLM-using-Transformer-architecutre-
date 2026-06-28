"""
Loss functions — measure how wrong the network's prediction is.

Training goal: adjust weights to make loss go DOWN.

Each loss provides:
  - compute()   -> scalar error (one number to minimize)
  - gradient()  -> how much to nudge each output (used in backprop next)
"""

import math


def _check_same_length(predicted: list[float], target: list[float], name: str) -> None:
    if len(predicted) != len(target):
        raise ValueError(
            f"{name}: predicted length {len(predicted)} != target length {len(target)}"
        )
    if len(predicted) == 0:
        raise ValueError(f"{name}: predicted and target must not be empty")


# ---------------------------------------------------------------------------
# Mean Squared Error (MSE) — regression
# Use with linear output activation (predict any real number).
# ---------------------------------------------------------------------------

def mse(predicted: list[float], target: list[float]) -> float:
    """
    MSE = average of (prediction - truth)^2

    Example: predict price 285000, truth 290000 -> error = 5000^2
    """
    _check_same_length(predicted, target, "mse")
    n = len(predicted)
    total = 0.0
    for p, t in zip(predicted, target):
        diff = p - t
        total += diff * diff
    return total / n


def mse_gradient(predicted: list[float], target: list[float]) -> list[float]:
    """
    d(MSE)/d(prediction) for each output.

    Tells backprop: "push this output up or down to reduce error."
    """
    _check_same_length(predicted, target, "mse_gradient")
    n = len(predicted)
    return [2.0 * (p - t) / n for p, t in zip(predicted, target)]


# ---------------------------------------------------------------------------
# Binary Cross-Entropy (BCE) — binary classification
# Use with sigmoid output (prediction in (0, 1) = probability).
# ---------------------------------------------------------------------------

def _clip_prob(p: float, eps: float = 1e-7) -> float:
    """Keep probabilities away from 0 and 1 so log() doesn't explode."""
    return max(eps, min(1.0 - eps, p))


def binary_cross_entropy(predicted: list[float], target: list[float]) -> float:
    """
    BCE = -[ y*log(p) + (1-y)*log(1-p) ]  averaged over outputs

    Example: predict spam prob 0.9, truth 1 (is spam) -> low loss (good)
             predict spam prob 0.1, truth 1 (is spam) -> high loss (bad)
    """
    _check_same_length(predicted, target, "binary_cross_entropy")
    n = len(predicted)
    total = 0.0
    for p, t in zip(predicted, target):
        p = _clip_prob(p)
        total += -(t * math.log(p) + (1.0 - t) * math.log(1.0 - p))
    return total / n


def binary_cross_entropy_gradient(
    predicted: list[float], target: list[float]
) -> list[float]:
    """
    d(BCE)/d(prediction) for each output.

    When prediction is wrong, gradient is large — strong signal to fix weights.
    """
    _check_same_length(predicted, target, "binary_cross_entropy_gradient")
    n = len(predicted)
    grads = []
    for p, t in zip(predicted, target):
        p = _clip_prob(p)
        grads.append((p - t) / (p * (1.0 - p)) / n)
    return grads


# ---------------------------------------------------------------------------
# Convenience wrapper (pairs loss + gradient for training loops later)
# ---------------------------------------------------------------------------

class Loss:
    """Bundles a loss function with its gradient."""

    def __init__(self, compute_fn, gradient_fn, name: str):
        self.compute = compute_fn
        self.gradient = gradient_fn
        self.name = name

    def __call__(self, predicted: list[float], target: list[float]) -> float:
        return self.compute(predicted, target)

    def __repr__(self) -> str:
        return f"Loss({self.name})"


mse_loss = Loss(mse, mse_gradient, "mse")
bce_loss = Loss(binary_cross_entropy, binary_cross_entropy_gradient, "binary_cross_entropy")
