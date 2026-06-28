"""
RoPE + multi-head self-attention demo.

Run:
    python attention_demo.py
"""

from attention import MultiHeadSelfAttention
from config import EMBED_DIM, HEAD_DIM, MAX_SEQ_LEN, NUM_HEADS
from embedding import TokenEmbedding
from rope import RoPECache
from text_tokenizer import load_tokenizer


def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def fmt_vector_preview(vec: list[float], n: int = 4) -> str:
    preview = ", ".join(f"{v:7.4f}" for v in vec[:n])
    return f"[{preview}, ...]"


def main() -> None:
    section("Model config")
    print(f"embed_dim   = {EMBED_DIM}")
    print(f"num_heads   = {NUM_HEADS}")
    print(f"head_dim    = {HEAD_DIM}")
    print(f"max_seq_len = {MAX_SEQ_LEN}")

    section("RoPE rotation example")
    rope = RoPECache(head_dim=HEAD_DIM, max_seq_len=8)
    vec = [0.1 * i for i in range(HEAD_DIM)]
    vec_pos0 = rope.apply(vec, 0)
    vec_pos3 = rope.apply(vec, 3)
    print(f"same vector at position 0 preview: {fmt_vector_preview(vec_pos0)}")
    print(f"same vector at position 3 preview: {fmt_vector_preview(vec_pos3)}")
    print("Different positions -> different rotations.")

    section("Text -> token embeddings")
    tokenizer = load_tokenizer()
    embedding = TokenEmbedding(seed=7)
    text = "hello world"
    token_ids = tokenizer.encode(text)
    hidden_states = embedding.forward(token_ids)
    print(f"text:      {text!r}")
    print(f"token_ids: {token_ids}")
    print(f"hidden:    {len(hidden_states)} x {len(hidden_states[0])}")

    section("Causal self-attention with RoPE")
    attention = MultiHeadSelfAttention(seed=42)
    print(attention)
    output = attention.forward(hidden_states, causal=True)
    print(f"attention output shape: {len(output)} x {len(output[0])}")
    print(f"position 0 preview: {fmt_vector_preview(output[0])}")
    print(f"position 1 preview: {fmt_vector_preview(output[1])}")

    grad_out = [[1.0 for _ in range(EMBED_DIM)] for _ in hidden_states]
    attention.zero_gradients()
    grad_in = attention.backward(grad_out)
    print(f"backward input grad shape: {len(grad_in)} x {len(grad_in[0])}")

    section("Pipeline so far")
    print("text")
    print("  -> GPT2Tokenizer.encode()")
    print("  -> TokenEmbedding")
    print("  -> MultiHeadSelfAttention (RoPE on Q/K, causal mask)")
    print("  -> (next) transformer block MLP + residuals + more layers")


if __name__ == "__main__":
    main()
