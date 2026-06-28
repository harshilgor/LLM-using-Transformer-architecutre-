"""
A single neuron built from scratch using only math and random.

Each neuron: output = activation( sum(weight_i * input_i) + bias )
"""

import math
import random


# ---------------------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------------------

def linear(x: float) -> float:
    """Identity — used for output neurons in regression."""
    return x


def relu(x: float) -> float:
    """ReLU — most common hidden-layer activation."""
    return max(0.0, x)


def sigmoid(x: float) -> float:
    """Sigmoid — squashes output to (0, 1). Good for binary classification."""
    # Clip to avoid overflow in exp()
    x = max(-500.0, min(500.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def tanh(x: float) -> float:
    """Tanh — squashes output to (-1, 1)."""
    return math.tanh(x)


def linear_derivative(_z: float, _output: float) -> float:
    return 1.0


def relu_derivative(z: float, _output: float) -> float:
    return 1.0 if z > 0.0 else 0.0


def sigmoid_derivative(_z: float, output: float) -> float:
    return output * (1.0 - output)


def tanh_derivative(_z: float, output: float) -> float:
    return 1.0 - (output * output)


# ---------------------------------------------------------------------------
# Neuron
# ---------------------------------------------------------------------------

class Neuron:
    """
    One neuron with learnable weights and a bias.

    Parameters
    ----------
    num_inputs : int
        How many values this neuron receives (one weight per input).
    activation : callable
        Function applied to the weighted sum before returning.
    weight_range : tuple[float, float]
        Uniform random range used to initialise weights and bias.
    """

    def __init__(
        self,
        num_inputs: int,
        activation=relu,
        weight_range: tuple[float, float] = (-1.0, 1.0),
    ):
        if num_inputs < 1:
            raise ValueError("num_inputs must be at least 1")

        low, high = weight_range
        self.weights = [random.uniform(low, high) for _ in range(num_inputs)]
        self.bias = random.uniform(low, high)
        self.activation = activation

        # Cached values from the last forward pass (needed for backprop later)
        self._last_inputs: list[float] | None = None
        self._last_z: float | None = None
        self._last_output: float | None = None
        self._grad_weights = [0.0 for _ in range(num_inputs)]
        self._grad_bias = 0.0

    # -- core math ----------------------------------------------------------

    @staticmethod
    def _weighted_sum(weights: list[float], inputs: list[float], bias: float) -> float:
        """z = w1*x1 + w2*x2 + ... + bias"""
        total = bias
        for w, x in zip(weights, inputs):
            total += w * x
        return total

    # -- forward pass -------------------------------------------------------

    def forward(self, inputs: list[float]) -> float:
        """
        Compute the neuron's output for a given input vector.

        Returns
        -------
        float
            activation( weighted_sum )
        """
        if len(inputs) != len(self.weights):
            raise ValueError(
                f"Expected {len(self.weights)} inputs, got {len(inputs)}"
            )

        z = self._weighted_sum(self.weights, inputs, self.bias)
        output = self.activation(z)

        self._last_inputs = list(inputs)
        self._last_z = z
        self._last_output = output
        return output

    # -- backward pass ------------------------------------------------------

    def _activation_derivative(self) -> float:
        if self._last_z is None or self._last_output is None:
            raise RuntimeError("Call forward() before backward().")

        if self.activation is relu:
            return relu_derivative(self._last_z, self._last_output)
        if self.activation is sigmoid:
            return sigmoid_derivative(self._last_z, self._last_output)
        if self.activation is tanh:
            return tanh_derivative(self._last_z, self._last_output)
        if self.activation is linear:
            return linear_derivative(self._last_z, self._last_output)

        raise ValueError(
            "Unsupported activation for backprop. "
            "Use linear, relu, sigmoid, or tanh."
        )

    def backward(self, grad_output: float) -> list[float]:
        """
        Backpropagate through this neuron.

        grad_output is dL/da for this neuron output.
        Returns dL/dx for each input value, to pass to the previous layer.
        """
        if self._last_inputs is None:
            raise RuntimeError("Call forward() before backward().")

        act_grad = self._activation_derivative()
        delta = grad_output * act_grad  # dL/dz

        for i, x_i in enumerate(self._last_inputs):
            self._grad_weights[i] += delta * x_i
        self._grad_bias += delta

        grad_inputs = [delta * w_i for w_i in self.weights]
        return grad_inputs

    def zero_gradients(self) -> None:
        self._grad_weights = [0.0 for _ in self.weights]
        self._grad_bias = 0.0

    def scale_gradients(self, factor: float) -> None:
        for i in range(len(self._grad_weights)):
            self._grad_weights[i] *= factor
        self._grad_bias *= factor

    def apply_gradients(self, learning_rate: float) -> None:
        """Gradient descent update for this neuron's parameters."""
        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * self._grad_weights[i]
        self.bias -= learning_rate * self._grad_bias

    # -- helpers ------------------------------------------------------------

    def __repr__(self) -> str:
        w_str = ", ".join(f"{w:.3f}" for w in self.weights)
        return (
            f"Neuron(weights=[{w_str}], bias={self.bias:.3f}, "
            f"activation={self.activation.__name__})"
        )