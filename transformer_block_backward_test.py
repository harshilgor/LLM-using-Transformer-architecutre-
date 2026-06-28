"""
Numerical gradient check for TransformerBlock backward.

Uses seq_len > 1 to verify per-token caching works.

Run:
    python transformer_block_backward_test.py
"""

import random

from rope import RoPECache
from transformer_block import TransformerBlock


def loss_from_output(output: list[list[float]]) -> float:
    return sum(value for row in output for value in row)


def main() -> None:
    random.seed(0)
    embed_dim = 8
    num_heads = 2
    seq_len = 3

    rope = RoPECache(head_dim=embed_dim // num_heads, max_seq_len=16)
    block = TransformerBlock(
        embed_dim=embed_dim,
        num_heads=num_heads,
        mlp_hidden_dim=16,
        rope_cache=rope,
        seed=1,
    )

    hidden = [
        [random.uniform(-0.1, 0.1) for _ in range(embed_dim)]
        for _ in range(seq_len)
    ]

    block.forward(hidden, causal=True)
    grad_output = [
        [1.0 for _ in range(embed_dim)] for _ in range(seq_len)
    ]

    block.zero_gradients()
    analytic_input_grad = block.backward(grad_output)
    analytic_q_weight_grad = block.attention.q_proj._grad_weights[0][0]
    analytic_gate_weight_grad = block.mlp.gate_proj._grad_weights[0][0]

    eps = 1e-4

    token_idx = 1
    dim_idx = 2
    base = hidden[token_idx][dim_idx]
    numeric_input = []
    for sign in (-1.0, 1.0):
        hidden[token_idx][dim_idx] = base + sign * eps
        out = block.forward(hidden, causal=True)
        numeric_input.append(loss_from_output(out))
    hidden[token_idx][dim_idx] = base
    numeric_input_grad = (numeric_input[1] - numeric_input[0]) / (2 * eps)

    q_weight = block.attention.q_proj.weights[0][0]
    numeric_q = []
    for sign in (-1.0, 1.0):
        block.attention.q_proj.weights[0][0] = q_weight + sign * eps
        out = block.forward(hidden, causal=True)
        numeric_q.append(loss_from_output(out))
    block.attention.q_proj.weights[0][0] = q_weight
    numeric_q_grad = (numeric_q[1] - numeric_q[0]) / (2 * eps)

    gate_weight = block.mlp.gate_proj.weights[0][0]
    numeric_gate = []
    for sign in (-1.0, 1.0):
        block.mlp.gate_proj.weights[0][0] = gate_weight + sign * eps
        out = block.forward(hidden, causal=True)
        numeric_gate.append(loss_from_output(out))
    block.mlp.gate_proj.weights[0][0] = gate_weight
    numeric_gate_grad = (numeric_gate[1] - numeric_gate[0]) / (2 * eps)

    print("TransformerBlock backward gradient check (seq_len=3)")
    print(f"input[{token_idx}][{dim_idx}] numeric:  {numeric_input_grad:.8f}")
    print(
        f"input[{token_idx}][{dim_idx}] analytic: "
        f"{analytic_input_grad[token_idx][dim_idx]:.8f}"
    )
    print(
        f"input abs error: "
        f"{abs(numeric_input_grad - analytic_input_grad[token_idx][dim_idx]):.8f}"
    )
    print(f"q weight numeric:  {numeric_q_grad:.8f}")
    print(f"q weight analytic: {analytic_q_weight_grad:.8f}")
    print(f"q weight abs error: {abs(numeric_q_grad - analytic_q_weight_grad):.8f}")
    print(f"gate weight numeric:  {numeric_gate_grad:.8f}")
    print(f"gate weight analytic: {analytic_gate_weight_grad:.8f}")
    print(
        f"gate weight abs error: "
        f"{abs(numeric_gate_grad - analytic_gate_weight_grad):.8f}"
    )

    input_ok = (
        abs(numeric_input_grad - analytic_input_grad[token_idx][dim_idx]) < 1e-3
    )
    q_ok = abs(numeric_q_grad - analytic_q_weight_grad) < 1e-3
    gate_ok = abs(numeric_gate_grad - analytic_gate_weight_grad) < 1e-3
    if input_ok and q_ok and gate_ok:
        print("PASS")
    else:
        print("FAIL")


if __name__ == "__main__":
    main()
