"""
GPU training on TinyStories — laptop-friendly by default.

Full-dataset training on ~2.1M stories takes days on a laptop. Defaults target
~30-60 minutes per run (25k stories, 512 context, 3 epochs).

Run:
    pip install datasets torch
    python -u train_gpu.py

For full TinyStories (cloud / desktop), set MAX_STORIES = None and expect days.
"""

from __future__ import annotations

import math
import os
import random
import time

import torch
from torch.utils.data import DataLoader, Dataset

from loss_history import LossHistory
from text_tokenizer import GPT2_VOCAB_SIZE, load_tokenizer
from tinystories_data import (
    TinyStoriesPackedIterableDataset,
    build_tinystories_packed_sequences,
)
from torch_lm import TorchLanguageModel, next_token_loss


# --- Laptop-friendly defaults (change MAX_STORIES=None for full dataset) ---
EMBED_DIM = 512
NUM_LAYERS = 6
NUM_HEADS = 8
MLP_HIDDEN_DIM = 4 * EMBED_DIM

MAX_STORIES: int | None = 25_000
VAL_MAX_STORIES: int | None = 2_000
SEQ_LEN = 512
CHUNK_STRIDE = 256
STORY_MAX_TOKENS = 512

BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 2
EPOCHS = 3
MAX_TRAIN_STEPS: int | None = None
LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 3e-5
WARMUP_STEPS = 200
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
USE_AMP = True
SEED = 42
LOG_EVERY = 50
VAL_BATCHES = 30
CHECKPOINT_EVERY_STEPS = 250

CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "lm_gpu_tinystories.pt")
BEST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "lm_gpu_tinystories_best.pt")
RESUME = True


class TokenSequenceDataset(Dataset):
    def __init__(self, sequences: list[list[int]]):
        if not sequences:
            raise ValueError("sequences must not be empty")
        self.sequences = sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.tensor(self.sequences[index], dtype=torch.long)


def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_context(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return torch.autocast(device_type="cpu", enabled=False)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def learning_rate_at_step(step: int, total_steps: int) -> float:
    if step < WARMUP_STEPS:
        return LEARNING_RATE * step / max(WARMUP_STEPS, 1)
    if total_steps <= WARMUP_STEPS:
        return MIN_LEARNING_RATE
    progress = (step - WARMUP_STEPS) / max(total_steps - WARMUP_STEPS, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LEARNING_RATE + (LEARNING_RATE - MIN_LEARNING_RATE) * cosine


def set_learning_rate(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def save_checkpoint(
    path: str,
    model: TorchLanguageModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    history: LossHistory,
    val_loss: float | None = None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "history": history.values,
            "val_loss": val_loss,
            "config": {
                "embed_dim": EMBED_DIM,
                "num_layers": NUM_LAYERS,
                "num_heads": NUM_HEADS,
                "mlp_hidden_dim": MLP_HIDDEN_DIM,
                "seq_len": SEQ_LEN,
                "vocab_size": GPT2_VOCAB_SIZE,
            },
        },
        path,
    )


def load_checkpoint_if_exists(
    path: str,
    model: TorchLanguageModel,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, int, LossHistory, float]:
    if not RESUME or not os.path.exists(path):
        return 0, 0, LossHistory(), float("inf")

    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    history = LossHistory()
    history.values = list(state.get("history", []))
    start_epoch = int(state.get("epoch", 0))
    start_step = int(state.get("step", 0))
    best_val = float(state.get("val_loss", float("inf")))
    print(f"resumed from {path} (epoch={start_epoch}, step={start_step})")
    return start_epoch, start_step, history, best_val


@torch.no_grad()
def evaluate(
    model: TorchLanguageModel,
    loader: DataLoader,
    device: torch.device,
    max_batches: int,
) -> float:
    model.eval()
    total_loss = 0.0
    batches = 0

    for batch in loader:
        if batches >= max_batches:
            break
        batch = batch.to(device, non_blocking=True)
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        with autocast_context(device, USE_AMP):
            logits = model(inputs)
            loss = next_token_loss(logits, targets)
        total_loss += float(loss.item())
        batches += 1

    model.train()
    return total_loss / max(batches, 1)


def build_train_loader(
    tokenizer,
    device: torch.device,
) -> DataLoader:
    if MAX_STORIES is None:
        print("train mode = streaming (full dataset — very slow on laptop)")
        dataset = TinyStoriesPackedIterableDataset(
            tokenizer,
            split="train",
            max_stories=None,
            seq_len=SEQ_LEN,
            stride=CHUNK_STRIDE,
            story_max_tokens=STORY_MAX_TOKENS,
        )
        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            drop_last=True,
            pin_memory=device.type == "cuda",
        )

    print("packing train sequences (one-time, faster than streaming)...")
    train_sequences = build_tinystories_packed_sequences(
        tokenizer,
        max_stories=MAX_STORIES,
        seq_len=SEQ_LEN,
        stride=CHUNK_STRIDE,
        split="train",
        story_max_tokens=STORY_MAX_TOKENS,
    )
    if not train_sequences:
        raise RuntimeError("No training sequences were built.")
    print(f"train sequences = {len(train_sequences)}")
    return DataLoader(
        TokenSequenceDataset(train_sequences),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=len(train_sequences) > BATCH_SIZE,
        pin_memory=device.type == "cuda",
    )


def train() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = get_device()

    section("Device")
    print(f"device = {device}")
    if device.type == "cuda":
        print(f"gpu    = {torch.cuda.get_device_name(device)}")
        print(
            f"amp    = {USE_AMP} "
            f"({'bf16' if torch.cuda.is_bf16_supported() else 'fp16'})"
        )

    section("Loading TinyStories")
    tokenizer = load_tokenizer()

    train_label = "all" if MAX_STORIES is None else f"{MAX_STORIES:,}"
    val_label = "all" if VAL_MAX_STORIES is None else f"{VAL_MAX_STORIES:,}"
    print(f"dataset: roneneldan/TinyStories")
    print(f"train stories = {train_label}")
    print(f"val stories   = {val_label}")
    print(f"seq_len       = {SEQ_LEN}")
    print(f"stride        = {CHUNK_STRIDE}")
    if MAX_TRAIN_STEPS is not None:
        print(f"max steps     = {MAX_TRAIN_STEPS}")

    print("building validation sequences...")
    val_sequences = build_tinystories_packed_sequences(
        tokenizer,
        max_stories=VAL_MAX_STORIES,
        seq_len=SEQ_LEN,
        stride=SEQ_LEN,
        split="validation",
        story_max_tokens=STORY_MAX_TOKENS,
    )
    if not val_sequences:
        raise RuntimeError("Validation set produced no sequences.")
    print(f"val sequences = {len(val_sequences)}")

    train_loader = build_train_loader(tokenizer, device)
    val_loader = DataLoader(
        TokenSequenceDataset(val_sequences),
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        pin_memory=device.type == "cuda",
    )

    section("Model")
    model = TorchLanguageModel(
        vocab_size=GPT2_VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        mlp_hidden_dim=MLP_HIDDEN_DIM,
        max_seq_len=SEQ_LEN,
    ).to(device)

    print(model)
    print(f"parameters       = {model.parameter_count():,}")
    print(f"batch_size       = {BATCH_SIZE}")
    print(f"grad_accum_steps = {GRAD_ACCUM_STEPS}")
    print(f"effective_batch  = {BATCH_SIZE * GRAD_ACCUM_STEPS}")
    print(f"epochs           = {EPOCHS}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )

    start_epoch, step, history, best_val_loss = load_checkpoint_if_exists(
        CHECKPOINT_PATH, model, optimizer, device
    )
    accum_step = 0
    started = time.time()
    steps_per_epoch = len(train_loader) // max(GRAD_ACCUM_STEPS, 1)
    if MAX_STORIES is not None:
        total_training_steps = steps_per_epoch * EPOCHS
    else:
        total_training_steps = ESTIMATED_STEPS_PER_EPOCH * EPOCHS
    if MAX_TRAIN_STEPS is not None:
        total_training_steps = min(total_training_steps, MAX_TRAIN_STEPS)

    section("Training")
    if MAX_STORIES is None:
        print("WARNING: full TinyStories can take days on a laptop.")
    else:
        print(
            f"~{steps_per_epoch} optimizer steps/epoch, "
            f"~{total_training_steps} total (laptop-friendly)"
        )
    model.train()

    stop_training = False
    for epoch in range(start_epoch + 1, EPOCHS + 1):
        epoch_loss = 0.0
        epoch_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for batch in train_loader:
            accum_step += 1
            batch = batch.to(device, non_blocking=True)
            inputs = batch[:, :-1]
            targets = batch[:, 1:]

            with autocast_context(device, USE_AMP):
                logits = model(inputs)
                loss = next_token_loss(logits, targets)
                loss = loss / GRAD_ACCUM_STEPS

            loss.backward()

            if accum_step % GRAD_ACCUM_STEPS == 0:
                step += 1
                set_learning_rate(
                    optimizer, learning_rate_at_step(step, total_training_steps)
                )
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                loss_value = float(loss.item()) * GRAD_ACCUM_STEPS
                epoch_loss += loss_value
                epoch_steps += 1

                if step == 1 or step % LOG_EVERY == 0:
                    elapsed = time.time() - started
                    tokens = step * BATCH_SIZE * GRAD_ACCUM_STEPS * (SEQ_LEN - 1)
                    tok_s = tokens / max(elapsed, 1e-6)
                    lr = optimizer.param_groups[0]["lr"]
                    print(
                        f"epoch={epoch}/{EPOCHS}  step={step}  "
                        f"loss={loss_value:.4f}  lr={lr:.2e}  "
                        f"tok/s={tok_s:,.0f}  elapsed={elapsed:.1f}s",
                        flush=True,
                    )

                if (
                    CHECKPOINT_EVERY_STEPS > 0
                    and step % CHECKPOINT_EVERY_STEPS == 0
                ):
                    save_checkpoint(
                        CHECKPOINT_PATH, model, optimizer, epoch, step, history
                    )
                    print(f"checkpoint @ step {step} -> {CHECKPOINT_PATH}", flush=True)

                if MAX_TRAIN_STEPS is not None and step >= MAX_TRAIN_STEPS:
                    stop_training = True
                    break

        if accum_step % GRAD_ACCUM_STEPS != 0 and not stop_training:
            step += 1
            set_learning_rate(
                optimizer, learning_rate_at_step(step, total_training_steps)
            )
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        avg_train_loss = epoch_loss / max(epoch_steps, 1)
        val_loss = evaluate(model, val_loader, device, VAL_BATCHES)
        history.record(epoch, val_loss)

        print(
            f"epoch={epoch}  train_loss={avg_train_loss:.4f}  "
            f"val_loss={val_loss:.4f}",
            flush=True,
        )

        save_checkpoint(
            CHECKPOINT_PATH, model, optimizer, epoch, step, history, val_loss
        )
        print(f"saved checkpoint -> {CHECKPOINT_PATH}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                BEST_CHECKPOINT_PATH,
                model,
                optimizer,
                epoch,
                step,
                history,
                val_loss,
            )
            print(f"new best val loss -> {BEST_CHECKPOINT_PATH}")

        if stop_training:
            print(f"reached MAX_TRAIN_STEPS={MAX_TRAIN_STEPS}, stopping.")
            break

    history.save_csv("lm_loss_history_gpu.csv")

    section("Loss curve (validation)")
    history.print_plot()
    print()
    print("Saved plot data to lm_loss_history_gpu.csv")

    section("Sample generation")
    checkpoint = (
        BEST_CHECKPOINT_PATH
        if os.path.exists(BEST_CHECKPOINT_PATH)
        else CHECKPOINT_PATH
    )
    if os.path.exists(checkpoint):
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        print(f"loaded weights from {checkpoint}")

    model.eval()
    prompt_ids = torch.tensor(
        [tokenizer.encode("Once upon a time")], dtype=torch.long, device=device
    )
    with torch.no_grad():
        generated = model.generate(prompt_ids, max_new_tokens=60, temperature=0.8)
    text = tokenizer.decode(generated[0].tolist())
    print(f"output: {text!r}")


# Used only when MAX_STORIES=None (full streaming mode)
ESTIMATED_STEPS_PER_EPOCH = 150_000


if __name__ == "__main__":
    train()
