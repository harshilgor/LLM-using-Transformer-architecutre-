"""
Full language model demo — LM head + next-token prediction.

Run:
    python model_demo.py
"""

from config import EMBED_DIM, NUM_LAYERS
from lm_loss import next_token_loss, top_k_tokens
from model import LanguageModel
from text_tokenizer import GPT2_VOCAB_SIZE, load_tokenizer


def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def safe_token_display(piece: str) -> str:
    return piece.encode("unicode_escape").decode("ascii")


def main() -> None:
    section("Language model")
    model = LanguageModel(seed=42)
    tokenizer = load_tokenizer()
    print(model)
    print(f"vocab_size  = {GPT2_VOCAB_SIZE}")
    print(f"embed_dim   = {EMBED_DIM}")
    print(f"num_layers  = {NUM_LAYERS}")

    text = "hello world"
    token_ids = tokenizer.encode(text)
    logits = model.forward(token_ids)

    section("Forward pass")
    print(f"text:        {text!r}")
    print(f"token_ids:   {token_ids}")
    print(f"logits shape: {len(logits)} x {len(logits[0])}")

    section("Next-token prediction")
    next_id = model.predict_next_token_id(token_ids)
    print(f"context:          {text!r}")
    predicted_piece = tokenizer.ids_to_tokens([next_id])[0]
    print(f"predicted token:  {safe_token_display(predicted_piece)!r}")
    print(f"predicted id:     {next_id}")

    top5 = top_k_tokens(logits[-1], k=5)
    print("top-5 logits at last position:")
    for token_id, score in top5:
        piece = tokenizer.ids_to_tokens([token_id])[0]
        piece_display = piece.encode("unicode_escape").decode("ascii")
        print(f"  id={token_id:5d}  logit={score:8.4f}  token={piece_display!r}")

    section("Next-token loss (untrained model)")
    longer = tokenizer.encode("hello world, this is a language model")
    longer_logits = model.forward(longer)
    loss = next_token_loss(longer_logits, longer)
    print(f"sequence ids: {longer}")
    print(f"next-token loss: {loss:.4f}")
    print("Lower is better. Untrained weights -> high loss is expected.")

    section("Greedy generation (few tokens)")
    prompt = "The future of AI"
    context = tokenizer.encode(prompt)
    print(f"prompt: {prompt!r}")
    for step in range(5):
        next_token = model.predict_next_token_id(context)
        context.append(next_token)
        piece = tokenizer.ids_to_tokens([next_token])[0]
        print(f"  step {step + 1}: id={next_token} token={safe_token_display(piece)!r}")
    print(f"generated text: {tokenizer.decode(context)!r}")

    section("Architecture")
    print("token IDs")
    print("  -> TokenEmbedding")
    print(f"  -> TransformerBlock x {NUM_LAYERS} (RoPE attention + SwiGLU)")
    print("  -> RMSNorm")
    print("  -> LMHead (1024 -> 50257)")
    print("  -> next-token logits")


if __name__ == "__main__":
    main()
