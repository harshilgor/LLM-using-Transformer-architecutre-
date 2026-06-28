"""
A layer = a row of neurons that all receive the same input vector.

If the layer has 3 inputs and 4 neurons, each neuron has its own weights
and bias, but all 4 see the same [x1, x2, x3]. The layer returns 4 outputs.
"""

from neuron import Neuron


class Layer:
    """
    A fully-connected (dense) layer of neurons.

    Parameters
    ----------
    num_inputs : int
        Size of the input vector each neuron receives.
    num_neurons : int
        How many neurons (outputs) in this layer.
    activation : callable
        Activation function shared by every neuron in the layer.
    weight_range : tuple[float, float]
        Random range for initial weights and biases.
    """

    def __init__(
        self,
        num_inputs: int,
        num_neurons: int,
        activation=None,
        weight_range: tuple[float, float] = (-1.0, 1.0),
    ):
        if num_inputs < 1:
            raise ValueError("num_inputs must be at least 1")
        if num_neurons < 1:
            raise ValueError("num_neurons must be at least 1")

        if activation is None:
            from neuron import relu
            activation = relu

        self.num_inputs = num_inputs
        self.num_neurons = num_neurons
        self.activation = activation

        self.neurons = [
            Neuron(num_inputs, activation=activation, weight_range=weight_range)
            for _ in range(num_neurons)
        ]

        self._last_inputs: list[float] | None = None
        self._last_outputs: list[float] | None = None

    def forward(self, inputs: list[float]) -> list[float]:
        """
        Pass the same input vector through every neuron in parallel.

        Returns
        -------
        list[float]
            One output per neuron — length equals num_neurons.
        """
        if len(inputs) != self.num_inputs:
            raise ValueError(
                f"Expected {self.num_inputs} inputs, got {len(inputs)}"
            )

        outputs = [neuron.forward(inputs) for neuron in self.neurons]

        self._last_inputs = list(inputs)
        self._last_outputs = outputs
        return outputs

    def backward(self, grad_outputs: list[float]) -> list[float]:
        """
        Backpropagate through every neuron in this layer.

        grad_outputs is dL/da for each neuron output in this layer.
        Returns dL/dx for the layer input vector.
        """
        if len(grad_outputs) != self.num_neurons:
            raise ValueError(
                f"Expected {self.num_neurons} output gradients, got {len(grad_outputs)}"
            )

        grad_inputs = [0.0 for _ in range(self.num_inputs)]
        for neuron, grad_out in zip(self.neurons, grad_outputs):
            neuron_grad_inputs = neuron.backward(grad_out)
            for i, grad_value in enumerate(neuron_grad_inputs):
                grad_inputs[i] += grad_value
        return grad_inputs

    def zero_gradients(self) -> None:
        for neuron in self.neurons:
            neuron.zero_gradients()

    def scale_gradients(self, factor: float) -> None:
        for neuron in self.neurons:
            neuron.scale_gradients(factor)

    def apply_gradients(self, learning_rate: float) -> None:
        for neuron in self.neurons:
            neuron.apply_gradients(learning_rate)

    def __repr__(self) -> str:
        return (
            f"Layer({self.num_inputs} inputs -> {self.num_neurons} neurons, "
            f"activation={self.activation.__name__})"
        )
