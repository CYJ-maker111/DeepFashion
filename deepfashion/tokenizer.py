"""Simple word-piece tokenizer tailored to DeepFashion descriptions."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List


TOKEN_PATTERN = re.compile(r"[A-Za-z']+|[0-9]+|[.,!?;]")


def tokenize(text: str) -> List[str]:
    return [m.group(0).lower() for m in TOKEN_PATTERN.finditer(text)]


SPECIAL_TOKENS = {
    "<pad>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<unk>": 3,
}


@dataclass
class SimpleTokenizer:
    stoi: dict
    itos: List[str]

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        min_freq: int = 2,
        extra_tokens: Iterable[str] | None = None,
    ):
        counter = Counter()
        for text in texts:
            counter.update(tokenize(text))
        vocab = dict(SPECIAL_TOKENS)
        sorted_tokens = sorted(
            [tok for tok, freq in counter.items() if freq >= min_freq]
        )
        offset = len(vocab)
        for i, tok in enumerate(sorted_tokens):
            vocab[tok] = offset + i
        if extra_tokens:
            for tok in extra_tokens:
                if tok not in vocab:
                    vocab[tok] = len(vocab)
        itos = [""] * len(vocab)
        for token, idx in vocab.items():
            itos[idx] = token
        return cls(stoi=vocab, itos=itos)

    @property
    def pad_token_id(self) -> int:
        return SPECIAL_TOKENS["<pad>"]

    @property
    def bos_token_id(self) -> int:
        return SPECIAL_TOKENS["<bos>"]

    @property
    def eos_token_id(self) -> int:
        return SPECIAL_TOKENS["<eos>"]

    def encode(self, text: str, max_length: int = 64) -> List[int]:
        tokens = [self.bos_token_id]
        for word in tokenize(text):
            tokens.append(self.stoi.get(word, SPECIAL_TOKENS["<unk>"]))
        tokens.append(self.eos_token_id)
        if len(tokens) < max_length:
            tokens.extend([self.pad_token_id] * (max_length - len(tokens)))
        else:
            tokens = tokens[: max_length - 1] + [self.eos_token_id]
        return tokens

    def decode(self, ids: Iterable[int]) -> str:
        words = []
        for idx in ids:
            if idx == self.eos_token_id:
                break
            if idx in (self.bos_token_id, self.pad_token_id):
                continue
            word = self.itos[idx] if idx < len(self.itos) else "<unk>"
            words.append(word)
        return " ".join(words)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"stoi": self.stoi, "itos": self.itos}, f)

    @classmethod
    def load(cls, path: str) -> "SimpleTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(stoi=payload["stoi"], itos=payload["itos"])

