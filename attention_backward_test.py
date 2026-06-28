"""
Numerical gradient check for attention backward.

Run:
    python attention_backward_test.py
"""

import random

from attention import MultiHeadSelfAttention
from rope import RoPECache


def loss_from_output(output: list[list[float]]) -> float:
    return sum(value for row in output for value in row)


def flatten_grad_q(attn: MultiHeadSelfAttention) -> list[float]:
    grads = []
    for row in attn.q_proj._grad_weights:
        grads.extend(row)
    return grads


def main() -> None:
    random.seed(0)
    embed_dim = 8
    num_heads = 2
    seq_len = 2

    rope = RoPECache(head_dim=embed_dim // num_heads, max_seq_len=16)
    attn = MultiHeadSelfAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        rope_cache=rope,
        seed=1,
    )

    hidden = [
        [random.uniform(-0.1, 0.1) for _ in range(embed_dim)]
        for _ in range(seq_len)
    ]

    output = attn.forward(hidden, causal=True)
    loss = loss_from_output(output)

    grad_output = [
        [1.0 for _ in range(embed_dim)] for _ in range(seq_len)
    ]
    attn.zero_gradients()
    attn.backward(grad_output)
    analytic = flatten_grad_q(attn)

    eps = 1e-4
    numeric = []
    weight = attn.q_proj.weights[0][0]
    index = (0, 0)

    for sign in (-1.0, 1.0):
        attn.q_proj.weights[index[0]][index[1]] = weight + sign * eps
        out = attn.forward(hidden, causal=True)
        numeric.append(loss_from_output(out))
    attn.q_proj.weights[index[0]][index[1]] = weight

    numeric_grad = (numeric[1] - numeric[0]) / (2 * eps)
    analytic_grad = attn.q_proj._grad_weights[index[0]][index[1]]

    print("Attention backward gradient check")
    print(f"numeric grad:  {numeric_grad:.8f}")
    print(f"analytic grad: {analytic_grad:.8f}")
    print(f"abs error:     {abs(numeric_grad - analytic_grad):.8f}")

    if abs(numeric_grad - analytic_grad) < 1e-3:
        print("PASS")
    else:
        print("FAIL")


if __name__ == "__main__":
    main()
