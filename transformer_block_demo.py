"""
Full transformer block demo.

Run:
    python transformer_block_demo.py
"""

from config import EMBED_DIM, MLP_HIDDEN_DIM, NUM_HEADS
from embedding import TokenEmbedding
from text_tokenizer import load_tokenizer
from transformer_block import TransformerBlock


def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def fmt_vector_preview(vec: list[float], n: int = 4) -> str:
    preview = ", ".join(f"{v:7.4f}" for v in vec[:n])
    return f"[{preview}, ...]"


def main() -> None:
    section("Transformer block config")
    print(f"embed_dim      = {EMBED_DIM}")
    print(f"num_heads      = {NUM_HEADS}")
    print(f"mlp_hidden_dim = {MLP_HIDDEN_DIM}")
    print("norm: RMSNorm (pre-norm)")
    print("mlp:  SwiGLU")
    print("attn: Multi-head causal self-attention + RoPE")

    section("Build block")
    block = TransformerBlock(seed=42)
    print(block)

    section("Text -> embeddings -> transformer block")
    tokenizer = load_tokenizer()
    embedding = TokenEmbedding(seed=7)

    text = "hello world"
    token_ids = tokenizer.encode(text)
    hidden = embedding.forward(token_ids)

    print(f"text:       {text!r}")
    print(f"token_ids:  {token_ids}")
    print(f"input shape: {len(hidden)} x {len(hidden[0])}")

    output = block.forward(hidden, causal=True)

    print(f"output shape: {len(output)} x {len(output[0])}")
    print(f"position 0 in:  {fmt_vector_preview(hidden[0])}")
    print(f"position 0 out: {fmt_vector_preview(output[0])}")
    print(f"position 1 out: {fmt_vector_preview(output[1])}")

    section("Inside one block")
    print("x = x + Attention(RMSNorm(x))   # RoPE on Q/K")
    print("x = x + SwiGLU(RMSNorm(x))")

    section("Next step")
    print("Stack multiple TransformerBlocks into a full language model")
    print("Add LM head: Linear(1024 -> 50257) for next-token prediction")


if __name__ == "__main__":
    main()
