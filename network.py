"""
Simple feedforward neural network built from Layer objects.
"""

import random

from layer import Layer


def make_batches(
    data: list[tuple[list[float], list[float]]],
    batch_size: int,
    shuffle: bool = True,
) -> list[list[tuple[list[float], list[float]]]]:
    """Split dataset into mini-batches for training."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    items = list(data)
    if shuffle:
        random.shuffle(items)

    batches: list[list[tuple[list[float], list[float]]]] = []
    for start in range(0, len(items), batch_size):
        batches.append(items[start : start + batch_size])
    return batches


class Network:
    def __init__(self, layers: list[Layer]):
        if len(layers) == 0:
            raise ValueError("Network needs at least one layer.")
        self.layers = layers

    def forward(self, inputs: list[float]) -> list[float]:
        current = inputs
        for layer in self.layers:
            current = layer.forward(current)
        return current

    def backward(self, grad_outputs: list[float]) -> list[float]:
        current_grad = grad_outputs
        for layer in reversed(self.layers):
            current_grad = layer.backward(current_grad)
        return current_grad

    def zero_gradients(self) -> None:
        for layer in self.layers:
            layer.zero_gradients()

    def scale_gradients(self, factor: float) -> None:
        for layer in self.layers:
            layer.scale_gradients(factor)

    def apply_gradients(self, learning_rate: float) -> None:
        for layer in self.layers:
            layer.apply_gradients(learning_rate)

    def train_batch(
        self,
        batch: list[tuple[list[float], list[float]]],
        loss_fn,
        optimizer,
    ) -> float:
        """
        One mini-batch update:
          1) accumulate gradients over batch examples
          2) average gradients
          3) optimizer step
        """
        if len(batch) == 0:
            raise ValueError("batch must not be empty")

        self.zero_gradients()
        total_loss = 0.0

        for inputs, target in batch:
            prediction = self.forward(inputs)
            total_loss += loss_fn.compute(prediction, target)
            grad_loss_wrt_output = loss_fn.gradient(prediction, target)
            self.backward(grad_loss_wrt_output)

        self.scale_gradients(1.0 / len(batch))
        optimizer.step(self)
        return total_loss / len(batch)

    def train_epoch(
        self,
        data: list[tuple[list[float], list[float]]],
        loss_fn,
        optimizer,
        batch_size: int = 2,
        shuffle: bool = True,
    ) -> float:
        """Train one full pass over the dataset using mini-batches."""
        batches = make_batches(data, batch_size=batch_size, shuffle=shuffle)
        total_loss = 0.0
        total_examples = 0

        for batch in batches:
            batch_loss = self.train_batch(batch, loss_fn, optimizer)
            total_loss += batch_loss * len(batch)
            total_examples += len(batch)

        return total_loss / total_examples

    def train_step(
        self,
        inputs: list[float],
        target: list[float],
        loss_fn,
        optimizer,
    ) -> float:
        """Convenience wrapper for one example (= batch size 1)."""
        return self.train_batch([(inputs, target)], loss_fn, optimizer)
