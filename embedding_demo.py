"""
Token embedding demo — text -> token IDs -> embedding vectors.

Run:
    python embedding_demo.py
"""

from embedding import EMBED_DIM, TokenEmbedding
from text_tokenizer import GPT2_VOCAB_SIZE, load_tokenizer


def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def fmt_vector_preview(vec: list[float], n: int = 6) -> str:
    preview = ", ".join(f"{v:7.4f}" for v in vec[:n])
    return f"[{preview}, ...]"


def main() -> None:
    section("GPT-2 Tokenizer + Token Embedding")
    tokenizer = load_tokenizer()
    embedding = TokenEmbedding(
        vocab_size=GPT2_VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        seed=7,
    )

    print(tokenizer)
    print(embedding)
    print(f"Total parameters (if fully allocated): {embedding.parameter_count:,}")
    print(f"Vector size per token: {EMBED_DIM}")

    text = "hello world"
    token_ids = tokenizer.encode(text)
    token_pieces = tokenizer.ids_to_tokens(token_ids)
    vectors = embedding.forward(token_ids)

    section("Text -> IDs -> Embeddings")
    print(f"Text:       {text!r}")
    print(f"Token IDs:  {token_ids}")
    print(f"Num tokens: {len(token_ids)}")
    print(f"Embeddings: {len(vectors)} vectors, each length {len(vectors[0])}")
    print()
    for token_id, piece, vector in zip(token_ids, token_pieces, vectors):
        piece_display = piece.encode("unicode_escape").decode("ascii")
        print(f"  id={token_id:5d}  token={piece_display!r}")
        print(f"    vector preview: {fmt_vector_preview(vector)}")

    section("Single token lookup")
    single_id = token_ids[0]
    single_vec = embedding.get_vector(single_id)
    print(f"get_vector({single_id}) length: {len(single_vec)}")
    print(f"preview: {fmt_vector_preview(single_vec)}")

    section("Backward pass check")
    fake_grad = [[1.0 for _ in range(EMBED_DIM)] for _ in token_ids]
    embedding.backward(fake_grad)
    grad_row = embedding._get_grad_row(token_ids[0])
    print(f"After backward, grad for token {token_ids[0]} starts with:")
    print(f"  {fmt_vector_preview(grad_row)}")
    print("Gradients accumulated into the rows that were used in forward().")

    section("Pipeline summary")
    print("text")
    print("  -> tokenizer.encode()     -> token IDs")
    print("  -> embedding.forward()    -> [seq_len, 1024] vectors")
    print("  -> (next) transformer / layers")
    print("  -> (next) output head     -> [vocab_size] logits per position")


if __name__ == "__main__":
    main()
