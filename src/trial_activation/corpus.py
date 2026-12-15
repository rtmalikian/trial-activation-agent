"""Corpus loading and chunking for protocol documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    heading: str
    text: str


def load_corpus(data_dir: str | Path) -> list[Chunk]:
    """Load markdown protocol docs and split them into heading-scoped chunks."""
    chunks: list[Chunk] = []
    for path in sorted(Path(data_dir).glob("*.md")):
        doc_id = path.stem
        heading = doc_id
        buffer: list[str] = []
        idx = 0

        def flush() -> None:
            nonlocal idx, buffer
            text = "\n".join(buffer).strip()
            if text:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}#{idx}",
                        doc_id=doc_id,
                        heading=heading,
                        text=text,
                    )
                )
                idx += 1
            buffer = []

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                flush()
                heading = line[3:].strip()
                buffer = [line]
            elif line.startswith("# "):
                flush()
                heading = line[2:].strip()
                buffer = [line]
            else:
                buffer.append(line)
        flush()
    return chunks


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())
