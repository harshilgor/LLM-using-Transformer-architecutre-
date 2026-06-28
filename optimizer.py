"""
Optimizers — apply accumulated gradients to network weights.

SGD (Stochastic Gradient Descent):
    weight = weight - learning_rate * gradient
"""


class SGD:
    """Classic gradient descent optimizer."""

    def __init__(self, learning_rate: float):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        self.learning_rate = learning_rate

    def step(self, network) -> None:
        """Apply one parameter update using gradients already in the network."""
        network.apply_gradients(self.learning_rate)

    def __repr__(self) -> str:
        return f"SGD(lr={self.learning_rate})"
