"""A bounded, local index with line-level evidence."""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

WORD = re.compile(r"[a-z0-9]+")
FILE = re.compile(r"(?<![\w./-])[\w./-]+\.(?:md|txt)\b", re.I)
STOP = frozenset("""
a about an and are as at be by can could describe do does for from give how i
in is it me of on or please show tell that the their there this to use using
what when where which who will with would you your documented docs documentation
""".split())
SKIP = {"node_modules", "vendor", "dist", "build", "__pycache__"}
MAX_BYTES = 128_000
MAX_DOCUMENTS = 1_000


def terms(text: str) -> set[str]:
    return set(WORD.findall(text.lower())) - STOP


@dataclass(frozen=True)
class Evidence:
    path: str
    start: int
    end: int
    text: str

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"


@dataclass(frozen=True)
class Hit:
    evidence: Evidence
    score: float
    coverage: float


class Index:
    def __init__(self, documents: dict[str, tuple[Evidence, ...]]):
        self.documents = documents
        self.entries = [
            (evidence, terms(evidence.text), terms(path))
            for path, lines in documents.items()
            for evidence in lines
        ]
        self.frequency = Counter(
            word for _, body, title in self.entries for word in body | title
        )

    @classmethod
    def from_folder(cls, root: Path) -> Index:
        root = root.resolve(strict=True)
        if not root.is_dir():
            raise ValueError("Select a directory containing documentation.")

        documents = {}
        for folder, dirs, files in os.walk(root, followlinks=False):
            directory = Path(folder)
            dirs[:] = sorted(
                name for name in dirs
                if not name.startswith(".") and name not in SKIP
                and not (directory / name).is_symlink()
            )
            for name in sorted(files):
                path = directory / name
                if (name.startswith(".") or path.suffix.lower() not in {".md", ".txt"}
                        or path.is_symlink() or not path.is_file()):
                    continue
                with path.open("rb") as source:
                    data = source.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES or b"\0" in data:
                    continue
                try:
                    lines = data.decode("utf-8-sig").splitlines()
                except UnicodeDecodeError:
                    continue
                relative = path.relative_to(root).as_posix()
                documents[relative] = tuple(
                    Evidence(relative, number, number, line.strip())
                    for number, line in enumerate(lines, 1)
                    if line.strip() and not line.lstrip().startswith(("#", "```", "~~~"))
                )
                if len(documents) >= MAX_DOCUMENTS:
                    return cls(documents)
        return cls(documents)

    def explicit_file(self, query: str) -> str | None:
        match = FILE.search(query)
        if not match:
            return None
        name = match.group()
        if name in self.documents:
            return name
        matches = [path for path in self.documents if Path(path).name == name]
        return matches[0] if len(matches) == 1 else name

    def ranked(self, query: str, path: str | None = None, limit: int = 3) -> list[Hit]:
        words = terms(FILE.sub("", query))
        if not words:
            return []

        hits = []
        for evidence, body, title in self.entries:
            if path is not None and evidence.path != path:
                continue
            in_body = words & body
            if not in_body:
                continue
            matched = in_body | (words & title)
            score = sum(
                (1 + math.log((len(self.entries) + 1) / (self.frequency[word] + 1)))
                * (1.0 if word in in_body else 0.35)
                for word in sorted(matched)
            )
            hits.append(Hit(evidence, score, len(matched) / len(words)))

        return sorted(hits, key=lambda hit: (
            -hit.score, -hit.coverage, hit.evidence.path, hit.evidence.start
        ))[:limit]
