from __future__ import annotations
import hashlib
import torch
from torch import nn


class HashTextEncoder(nn.Module):
    """Dependency-free encoder; replace with a local multilingual HF encoder."""
    def __init__(self, hidden_size: int = 128, vocab_size: int = 16384):
        super().__init__()
        self.hidden_size, self.vocab_size = hidden_size, vocab_size
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, texts: list[str]) -> torch.Tensor:
        dev = self.embedding.weight.device
        rows = []
        for text in texts:
            toks = str(text).split() or list(str(text)) or ["<empty>"]
            rows.append([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=4).digest(), "little") % self.vocab_size for t in toks[:128]])
        width = max(len(x) for x in rows)
        ids = torch.zeros((len(rows), width), dtype=torch.long, device=dev)
        for i, row in enumerate(rows): ids[i, :len(row)] = torch.tensor(row, device=dev)
        mask = (ids != 0).float().unsqueeze(-1)
        return self.norm((self.embedding(ids) * mask).sum(1) / mask.sum(1).clamp_min(1.0))
