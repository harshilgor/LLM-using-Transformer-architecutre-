"""
Train the language model on TinyStories (CPU, pure Python).

This is slow by design. For GPU training use:
    python train_gpu.py

Run:
    pip install datasets
    python train.py
"""

from __future__ import annotations

import random
import time

from loss_history import LossHistory
from model import LanguageModel
from text_tokenizer import GPT2_VOCAB_SIZE, load_tokenizer
from tinystories_data import build_tinystories_sequences


# Small dev config — increase for serious training (ideally on GPU).
EMBED_DIM = 128
NUM_LAYERS = 2
NUM_HEADS = 4
MLP_HIDDEN_DIM = 512

MAX_STORIES = 50
SEQ_LEN = 64
EPOCHS = 3
LEARNING_RATE = 3e-4
SEED = 42


def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def main() -> None:
    random.seed(SEED)

    section("Loading TinyStories")
    print('dataset: roneneldan/TinyStories')
    print(f"max_stories = {MAX_STORIES}")
    print(f"seq_len     = {SEQ_LEN}")

    tokenizer = load_tokenizer()
    sequences = build_tinystories_sequences(
        tokenizer,
        max_stories=MAX_STORIES,
        seq_len=SEQ_LEN,
    )
    if not sequences:
        raise RuntimeError("No training sequences were built. Try increasing max_stories.")

    random.shuffle(sequences)
    print(f"training sequences: {len(sequences)}")

    section("Model")
    model = LanguageModel(
        vocab_size=GPT2_VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        mlp_hidden_dim=MLP_HIDDEN_DIM,
        seed=SEED,
    )
    print(model)
    print(f"embed_dim      = {EMBED_DIM}")
    print(f"num_layers     = {NUM_LAYERS}")
    print(f"num_heads      = {NUM_HEADS}")
    print(f"mlp_hidden_dim = {MLP_HIDDEN_DIM}")
    print(f"learning_rate  = {LEARNING_RATE}")

    history = LossHistory()
    total_steps = EPOCHS * len(sequences)

    section("Training")
    step = 0
    started = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_loss = 0.0

        for token_ids in sequences:
            step += 1
            loss = model.train_step(token_ids, learning_rate=LEARNING_RATE)
            epoch_loss += loss

            if step == 1 or step % 10 == 0 or step == total_steps:
                elapsed = time.time() - started
                print(
                    f"epoch={epoch}/{EPOCHS}  "
                    f"step={step}/{total_steps}  "
                    f"loss={loss:.4f}  "
                    f"elapsed={elapsed:.1f}s"
                )

        avg_loss = epoch_loss / len(sequences)
        history.record(epoch, avg_loss)
        print(f"epoch={epoch}  avg_loss={avg_loss:.4f}")

    history.save_csv("lm_loss_history.csv")

    section("Loss curve")
    history.print_plot()
    print()
    print("Saved plot data to lm_loss_history.csv")

    section("Sample generation")
    prompt = "Once upon a time"
    prompt_ids = tokenizer.encode(prompt)
    generated = list(prompt_ids)

    for _ in range(20):
        next_id = model.predict_next_token_id(generated)
        generated.append(next_id)

    print(f"prompt: {prompt!r}")
    print(f"output: {tokenizer.decode(generated)!r}")


if __name__ == "__main__":
    main()
