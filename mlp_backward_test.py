"""
Numerical gradient check for SwiGLU MLP backward.

Run:
    python mlp_backward_test.py
"""

import random

from mlp import SwiGLUMLP


def loss_from_output(output: list[float]) -> float:
    return sum(output)


def main() -> None:
    random.seed(0)
    embed_dim = 8
    hidden_dim = 16

    mlp = SwiGLUMLP(embed_dim=embed_dim, hidden_dim=hidden_dim, seed=1)
    inputs = [random.uniform(-0.3, 0.3) for _ in range(embed_dim)]

    mlp.forward(inputs)
    grad_output = [1.0 for _ in range(embed_dim)]

    mlp.zero_gradients()
    analytic_input_grad = mlp.backward(grad_output)
    analytic_gate_weight_grad = mlp.gate_proj._grad_weights[0][0]
    analytic_down_weight_grad = mlp.down_proj._grad_weights[0][0]

    eps = 1e-4

    input_idx = 2
    base_input = inputs[input_idx]
    numeric_input = []
    for sign in (-1.0, 1.0):
        inputs[input_idx] = base_input + sign * eps
        out = mlp.forward(inputs)
        numeric_input.append(loss_from_output(out))
    inputs[input_idx] = base_input
    numeric_input_grad = (numeric_input[1] - numeric_input[0]) / (2 * eps)

    gate_weight = mlp.gate_proj.weights[0][0]
    numeric_gate = []
    for sign in (-1.0, 1.0):
        mlp.gate_proj.weights[0][0] = gate_weight + sign * eps
        out = mlp.forward(inputs)
        numeric_gate.append(loss_from_output(out))
    mlp.gate_proj.weights[0][0] = gate_weight
    numeric_gate_grad = (numeric_gate[1] - numeric_gate[0]) / (2 * eps)

    down_weight = mlp.down_proj.weights[0][0]
    numeric_down = []
    for sign in (-1.0, 1.0):
        mlp.down_proj.weights[0][0] = down_weight + sign * eps
        out = mlp.forward(inputs)
        numeric_down.append(loss_from_output(out))
    mlp.down_proj.weights[0][0] = down_weight
    numeric_down_grad = (numeric_down[1] - numeric_down[0]) / (2 * eps)

    print("SwiGLU MLP backward gradient check")
    print(f"input[{input_idx}] numeric:  {numeric_input_grad:.8f}")
    print(f"input[{input_idx}] analytic: {analytic_input_grad[input_idx]:.8f}")
    print(
        f"input abs error:              "
        f"{abs(numeric_input_grad - analytic_input_grad[input_idx]):.8f}"
    )
    print(f"gate weight numeric:  {numeric_gate_grad:.8f}")
    print(f"gate weight analytic: {analytic_gate_weight_grad:.8f}")
    print(
        f"gate weight abs error: "
        f"{abs(numeric_gate_grad - analytic_gate_weight_grad):.8f}"
    )
    print(f"down weight numeric:  {numeric_down_grad:.8f}")
    print(f"down weight analytic: {analytic_down_weight_grad:.8f}")
    print(
        f"down weight abs error: "
        f"{abs(numeric_down_grad - analytic_down_weight_grad):.8f}"
    )

    input_ok = abs(numeric_input_grad - analytic_input_grad[input_idx]) < 1e-3
    gate_ok = abs(numeric_gate_grad - analytic_gate_weight_grad) < 1e-3
    down_ok = abs(numeric_down_grad - analytic_down_weight_grad) < 1e-3
    if input_ok and gate_ok and down_ok:
        print("PASS")
    else:
        print("FAIL")


if __name__ == "__main__":
    main()
