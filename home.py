"""
End-to-end training demo from scratch.

Run:
    python home.py
"""

import random

from layer import Layer
from loss import bce_loss
from loss_history import LossHistory
from network import Network
from neuron import sigmoid, tanh
from optimizer import SGD


def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def fmt(vec: list[float]) -> str:
    return "[" + ", ".join(f"{v:7.4f}" for v in vec) + "]"


def build_xor_network() -> Network:
    """
    Small network for XOR:
      input(2) -> hidden tanh(4) -> output sigmoid(1)
    """
    hidden = Layer(num_inputs=2, num_neurons=4, activation=tanh, weight_range=(-1.0, 1.0))
    output = Layer(num_inputs=4, num_neurons=1, activation=sigmoid, weight_range=(-1.0, 1.0))
    return Network([hidden, output])


def xor_dataset() -> list[tuple[list[float], list[float]]]:
    return [
        ([0.0, 0.0], [0.0]),
        ([0.0, 1.0], [1.0]),
        ([1.0, 0.0], [1.0]),
        ([1.0, 1.0], [0.0]),
    ]


def evaluate(net: Network, data: list[tuple[list[float], list[float]]]) -> None:
    section("Model Predictions")
    correct = 0
    for inputs, target in data:
        prediction = net.forward(inputs)[0]
        pred_label = 1.0 if prediction >= 0.5 else 0.0
        if pred_label == target[0]:
            correct += 1
        print(
            f"input={fmt(inputs)}  target={target[0]:.0f}  "
            f"pred_prob={prediction:.4f}  pred_label={int(pred_label)}"
        )
    accuracy = correct / len(data)
    print(f"\nAccuracy: {accuracy * 100:.1f}%")


def main() -> None:
    random.seed(7)
    data = xor_dataset()
    net = build_xor_network()
    optimizer = SGD(learning_rate=0.2)
    history = LossHistory()

    section("Backprop Training on XOR")
    print("Architecture: input(2) -> hidden tanh(4) -> output sigmoid(1)")
    print("Loss: binary cross-entropy")
    print("Optimizer: SGD")
    print("Batch size: 2")

    epochs = 8000
    batch_size = 2

    for epoch in range(1, epochs + 1):
        avg_loss = net.train_epoch(
            data=data,
            loss_fn=bce_loss,
            optimizer=optimizer,
            batch_size=batch_size,
            shuffle=True,
        )
        history.record(epoch, avg_loss)

        if epoch == 1 or epoch % 800 == 0:
            print(f"epoch={epoch:4d}  avg_loss={avg_loss:.6f}")

    history.save_csv("loss_history.csv")

    section("Loss Curve (ASCII)")
    history.print_plot()

    print()
    print("Saved plot data to loss_history.csv")

    evaluate(net, xor_dataset())


if __name__ == "__main__":
    main()
