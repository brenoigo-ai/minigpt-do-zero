from __future__ import annotations

import json
from pathlib import Path


class CharTokenizer:
    """Tokenizador em nível de caractere com mapeamento determinístico."""

    def __init__(self, chars: list[str]) -> None:
        if not chars:
            raise ValueError("O vocabulário não pode ser vazio.")
        self.vocab = sorted(set(chars))
        self.stoi = {ch: idx for idx, ch in enumerate(self.vocab)}
        self.itos = {idx: ch for idx, ch in enumerate(self.vocab)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        return cls(list(text))

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for ch in text:
            if ch not in self.stoi:
                raise ValueError(f"Caractere fora do vocabulário: {ch!r}")
            ids.append(self.stoi[ch])
        return ids

    def decode(self, ids: list[int]) -> str:
        chars: list[str] = []
        for idx in ids:
            if idx not in self.itos:
                raise ValueError(f"Índice fora do vocabulário: {idx}")
            chars.append(self.itos[idx])
        return "".join(chars)

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.vocab, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> CharTokenizer:
        vocab = json.loads(path.read_text(encoding="utf-8"))
        return cls(vocab)