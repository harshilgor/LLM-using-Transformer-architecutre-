"""
GPT-2 tokenizer for this project.

Uses Hugging Face's pretrained GPT-2 BPE tokenizer (vocab size 50,257).
Downloaded once on first use, then cached locally.
"""

from __future__ import annotations

GPT2_MODEL_NAME = "gpt2"
GPT2_VOCAB_SIZE = 50257


class GPT2Tokenizer:
    """Wrapper around Hugging Face's GPT-2 tokenizer."""

    def __init__(self) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(GPT2_MODEL_NAME)

    def encode(self, text: str) -> list[int]:
        """Convert text to a list of token IDs."""
        return self._tokenizer.encode(text)

    def encode_truncated(self, text: str, max_length: int) -> list[int]:
        """Encode text, truncating to max_length tokens."""
        return self._tokenizer.encode(
            text,
            max_length=max_length,
            truncation=True,
            add_special_tokens=False,
        )

    def decode(self, token_ids: list[int]) -> str:
        """Convert token IDs back to text."""
        return self._tokenizer.decode(token_ids)

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.vocab_size

    def ids_to_tokens(self, token_ids: list[int]) -> list[str]:
        """Map IDs to subword token strings (for debugging)."""
        return self._tokenizer.convert_ids_to_tokens(token_ids)

    def tokenize(self, text: str) -> list[str]:
        """Return subword pieces for a text string."""
        return self.ids_to_tokens(self.encode(text))

    def encode_with_special_tokens(self, text: str) -> list[int]:
        """Encode with GPT-2 special tokens (e.g. <|endoftext|>) when applicable."""
        return self._tokenizer.encode(text, add_special_tokens=True)

    def __repr__(self) -> str:
        return f"GPT2Tokenizer(vocab_size={self.vocab_size})"


def load_tokenizer() -> GPT2Tokenizer:
    """Load the project's GPT-2 tokenizer."""
    return GPT2Tokenizer()
