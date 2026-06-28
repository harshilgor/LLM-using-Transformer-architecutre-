"""
TinyStories dataset helpers.

Loads stories via Hugging Face datasets and chunks them into token sequences
for next-token language modeling.

    pip install datasets
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch.utils.data import IterableDataset

from text_tokenizer import GPT2Tokenizer, load_tokenizer

GPT2_EOT_TOKEN_ID = 50256


def load_tinystories_dataset(split: str = "train", max_rows: int | None = None):
    """
    Load TinyStories from Hugging Face.

    Use max_rows to fetch only the first N stories, e.g. split="train[:50]".
    """
    from datasets import load_dataset

    if max_rows is not None:
        split = f"{split}[:{max_rows}]"
    return load_dataset("roneneldan/TinyStories", split=split)


def chunk_token_ids(
    token_ids: list[int],
    seq_len: int,
    stride: int | None = None,
) -> list[list[int]]:
    """
    Split one token list into fixed-length training sequences.

    Each chunk has length seq_len. Positions 0..seq_len-2 predict tokens 1..seq_len-1.
    """
    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    if len(token_ids) < seq_len:
        return []

    step = seq_len if stride is None else stride
    if step < 1:
        raise ValueError("stride must be at least 1")

    chunks: list[list[int]] = []
    for start in range(0, len(token_ids) - seq_len + 1, step):
        chunks.append(token_ids[start : start + seq_len])
    return chunks


def build_tinystories_sequences(
    tokenizer: GPT2Tokenizer | None = None,
    *,
    max_stories: int = 100,
    seq_len: int = 64,
    stride: int | None = None,
    split: str = "train",
) -> list[list[int]]:
    """
    Load TinyStories, tokenize stories, and return training sequences.

    Parameters
    ----------
    max_stories:
        Cap how many stories to read (keeps first runs fast).
    seq_len:
        Tokens per training example.
    stride:
        Window step when chunking long stories. Defaults to seq_len (no overlap).
    """
    if tokenizer is None:
        tokenizer = load_tokenizer()

    dataset = load_tinystories_dataset(split=split, max_rows=max_stories)
    sequences: list[list[int]] = []

    for row in dataset:

        text = row["text"]
        if not text or not text.strip():
            continue

        token_ids = tokenizer.encode(text)
        sequences.extend(chunk_token_ids(token_ids, seq_len=seq_len, stride=stride))

    return sequences


def build_tinystories_packed_sequences(
    tokenizer: GPT2Tokenizer | None = None,
    *,
    max_stories: int | None = 100,
    seq_len: int = 1024,
    stride: int | None = None,
    split: str = "train",
    eot_token_id: int = GPT2_EOT_TOKEN_ID,
    story_max_tokens: int = 1024,
) -> list[list[int]]:
    """
    Pack many short stories into one token stream, then chunk.

    Use this for long context windows (e.g. 1024+) so training still gets
    enough examples when individual stories are shorter than seq_len.
    """
    if tokenizer is None:
        tokenizer = load_tokenizer()

    dataset = load_tinystories_dataset(split=split, max_rows=max_stories)
    token_stream: list[int] = []

    for index, row in enumerate(dataset):
        if index > 0 and index % 5000 == 0:
            print(f"  tokenized {index} stories...", flush=True)
        text = row["text"]
        if not text or not text.strip():
            continue
        token_stream.extend(
            tokenizer.encode_truncated(text, story_max_tokens)
        )
        token_stream.append(eot_token_id)

    return chunk_token_ids(token_stream, seq_len=seq_len, stride=stride)


class TinyStoriesPackedIterableDataset(IterableDataset):
    """
    Stream TinyStories, pack stories into fixed-length token windows.

    One epoch = one full pass over the Hugging Face split.
    """

    def __init__(
        self,
        tokenizer: GPT2Tokenizer | None = None,
        *,
        split: str = "train",
        max_stories: int | None = None,
        seq_len: int = 1024,
        stride: int = 512,
        eot_token_id: int = GPT2_EOT_TOKEN_ID,
        story_max_tokens: int = 1024,
    ):
        self.tokenizer = tokenizer or load_tokenizer()
        self.split = split
        self.max_stories = max_stories
        self.seq_len = seq_len
        self.stride = stride
        self.eot_token_id = eot_token_id
        self.story_max_tokens = story_max_tokens

    def __iter__(self) -> Iterator[torch.Tensor]:
        dataset = load_tinystories_dataset(split=self.split, max_rows=self.max_stories)
        buffer: list[int] = []

        for row in dataset:
            text = row["text"]
            if not text or not text.strip():
                continue

            token_ids = self.tokenizer.encode_truncated(text, self.story_max_tokens)
            buffer.extend(token_ids)
            buffer.append(self.eot_token_id)

            while len(buffer) >= self.seq_len:
                yield torch.tensor(buffer[: self.seq_len], dtype=torch.long)
                buffer = buffer[self.stride :]
