"""
Numerical gradient check for RMSNorm backward.

Run:
    python rms_norm_backward_test.py
"""

import random

from rms_norm import RMSNorm


def loss_from_output(output: list[float]) -> float:
    return sum(output)


def main() -> None:
    random.seed(0)
    dim = 8

    norm = RMSNorm(dim, seed=1)
    inputs = [random.uniform(-0.5, 0.5) for _ in range(dim)]

    output = norm.forward(inputs)
    grad_output = [1.0 for _ in range(dim)]

    norm.zero_gradients()
    analytic_input_grad = norm.backward(grad_output)
    analytic_weight_grad = list(norm._grad_weight)

    eps = 1e-4

    # Check one input dimension
    input_idx = 2
    base = inputs[input_idx]
    numeric_input = []
    for sign in (-1.0, 1.0):
        inputs[input_idx] = base + sign * eps
        out = norm.forward(inputs)
        numeric_input.append(loss_from_output(out))
    inputs[input_idx] = base
    numeric_input_grad = (numeric_input[1] - numeric_input[0]) / (2 * eps)

    # Check one weight
    weight_idx = 3
    base_weight = norm.weight[weight_idx]
    numeric_weight = []
    for sign in (-1.0, 1.0):
        norm.weight[weight_idx] = base_weight + sign * eps
        out = norm.forward(inputs)
        numeric_weight.append(loss_from_output(out))
    norm.weight[weight_idx] = base_weight
    numeric_weight_grad = (numeric_weight[1] - numeric_weight[0]) / (2 * eps)

    print("RMSNorm backward gradient check")
    print(f"input[{input_idx}] numeric:  {numeric_input_grad:.8f}")
    print(f"input[{input_idx}] analytic: {analytic_input_grad[input_idx]:.8f}")
    print(
        f"input abs error:              "
        f"{abs(numeric_input_grad - analytic_input_grad[input_idx]):.8f}"
    )
    print(f"weight[{weight_idx}] numeric:  {numeric_weight_grad:.8f}")
    print(f"weight[{weight_idx}] analytic: {analytic_weight_grad[weight_idx]:.8f}")
    print(
        f"weight abs error:             "
        f"{abs(numeric_weight_grad - analytic_weight_grad[weight_idx]):.8f}"
    )

    input_ok = abs(numeric_input_grad - analytic_input_grad[input_idx]) < 1e-3
    weight_ok = abs(numeric_weight_grad - analytic_weight_grad[weight_idx]) < 1e-3
    if input_ok and weight_ok:
        print("PASS")
    else:
        print("FAIL")


if __name__ == "__main__":
    main()
