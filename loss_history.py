"""
Track training loss over epochs and export/plot it.
"""


class LossHistory:
    """Stores (epoch, loss) pairs for analysis and visualization."""

    def __init__(self) -> None:
        self.values: list[tuple[int, float]] = []

    def record(self, epoch: int, loss: float) -> None:
        self.values.append((epoch, loss))

    def latest(self) -> float | None:
        if not self.values:
            return None
        return self.values[-1][1]

    def save_csv(self, path: str) -> None:
        """Save epoch/loss pairs for plotting in Excel, Google Sheets, etc."""
        with open(path, "w", encoding="utf-8") as file:
            file.write("epoch,loss\n")
            for epoch, loss in self.values:
                file.write(f"{epoch},{loss}\n")

    def plot_ascii(self, width: int = 56, height: int = 12) -> str:
        """
        Build a simple terminal chart (no external plotting libraries).
        """
        if not self.values:
            return "(no loss data yet)"

        losses = [loss for _, loss in self.values]
        min_loss = min(losses)
        max_loss = max(losses)
        span = max_loss - min_loss
        if span == 0:
            span = 1.0

        grid = [[" " for _ in range(width)] for _ in range(height)]

        for i, loss in enumerate(losses):
            x = 0 if len(losses) == 1 else round(i * (width - 1) / (len(losses) - 1))
            normalized = (loss - min_loss) / span
            y = height - 1 - round(normalized * (height - 1))
            grid[y][x] = "*"

        lines = ["".join(row) for row in grid]
        header = f"loss max={max_loss:.6f}"
        footer = f"loss min={min_loss:.6f}   epochs={len(self.values)}"
        return "\n".join([header, *lines, footer])

    def print_plot(self, width: int = 56, height: int = 12) -> None:
        print(self.plot_ascii(width=width, height=height))
