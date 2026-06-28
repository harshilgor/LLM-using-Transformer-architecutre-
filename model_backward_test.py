"""
Numerical gradient check for LanguageModel backward.

Run:
    python model_backward_test.py
"""

import random

from model import LanguageModel


def loss_from_logits(logits: list[list[float]]) -> float:
    return sum(value for row in logits for value in row)


def main() -> None:
    random.seed(0)
    vocab_size = 32
    embed_dim = 8
    num_heads = 2
    seq_len = 3

    model = LanguageModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_layers=1,
        num_heads=num_heads,
        mlp_hidden_dim=16,
        seed=1,
    )
    token_ids = [3, 7, 12]

    logits = model.forward(token_ids)
    grad_logits = [
        [1.0 for _ in range(vocab_size)] for _ in range(seq_len)
    ]

    model.zero_gradients()
    model.backward(grad_logits)

    token_idx = 1
    dim_idx = 2
    token_id = token_ids[token_idx]
    analytic_embed_grad = model.embedding._grad_weights[token_id][dim_idx]
    analytic_lm_weight_grad = model.lm_head.proj._grad_weights[0][0]

    eps = 1e-4

    row = model.embedding._get_weight_row(token_id)
    base = row[dim_idx]
    numeric_embed = []
    for sign in (-1.0, 1.0):
        row[dim_idx] = base + sign * eps
        out = model.forward(token_ids)
        numeric_embed.append(loss_from_logits(out))
    row[dim_idx] = base
    numeric_embed_grad = (numeric_embed[1] - numeric_embed[0]) / (2 * eps)

    lm_weight = model.lm_head.proj.weights[0][0]
    numeric_lm = []
    for sign in (-1.0, 1.0):
        model.lm_head.proj.weights[0][0] = lm_weight + sign * eps
        out = model.forward(token_ids)
        numeric_lm.append(loss_from_logits(out))
    model.lm_head.proj.weights[0][0] = lm_weight
    numeric_lm_grad = (numeric_lm[1] - numeric_lm[0]) / (2 * eps)

    print("LanguageModel backward gradient check (seq_len=3)")
    print(f"embed[{token_id}][{dim_idx}] numeric:  {numeric_embed_grad:.8f}")
    print(f"embed[{token_id}][{dim_idx}] analytic: {analytic_embed_grad:.8f}")
    print(
        f"embed abs error: "
        f"{abs(numeric_embed_grad - analytic_embed_grad):.8f}"
    )
    print(f"lm head weight numeric:  {numeric_lm_grad:.8f}")
    print(f"lm head weight analytic: {analytic_lm_weight_grad:.8f}")
    print(
        f"lm head abs error: "
        f"{abs(numeric_lm_grad - analytic_lm_weight_grad):.8f}"
    )

    embed_ok = abs(numeric_embed_grad - analytic_embed_grad) < 1e-3
    lm_ok = abs(numeric_lm_grad - analytic_lm_weight_grad) < 1e-3
    if embed_ok and lm_ok:
        print("PASS")
    else:
        print("FAIL")


if __name__ == "__main__":
    main()
