"""
GPT-2 tokenizer demo.

Run:
    python tokenizer_demo.py
"""

from text_tokenizer import GPT2_VOCAB_SIZE, load_tokenizer


def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def safe_token_display(piece: str) -> str:
    """Make GPT-2 token pieces printable on Windows terminals."""
    return piece.encode("unicode_escape").decode("ascii")


def show_tokens(tokenizer, text: str) -> None:
    ids = tokenizer.encode(text)
    pieces = tokenizer.ids_to_tokens(ids)
    decoded = tokenizer.decode(ids)

    print(f"Text:    {text!r}")
    print(f"IDs:     {ids}")
    print(f"Tokens:  {[safe_token_display(p) for p in pieces]}")
    print(f"Decode:  {decoded!r}")
    print()


def main() -> None:
    section("GPT-2 Tokenizer")
    tokenizer = load_tokenizer()
    print(tokenizer)
    print(f"Fixed vocabulary size for this project: {GPT2_VOCAB_SIZE}")

    section("Basic encode / decode")
    show_tokens(tokenizer, "hello world")
    show_tokens(tokenizer, "neural networks are fascinating")
    show_tokens(tokenizer, "unhappiness")

    section("Subwords vs whole words")
    print("BPE splits text into frequent subword pieces:")
    show_tokens(tokenizer, "tokenization")
    show_tokens(tokenizer, "ChatGPT")

    section("For your language model")
    print(f"vocab_size = {tokenizer.vocab_size}")
    print("Your model input  = list of token IDs from tokenizer.encode(text)")
    print("Your model output = logits of shape [vocab_size] per position")


if __name__ == "__main__":
    main()
