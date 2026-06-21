from __future__ import annotations

import re
import unicodedata
from collections import Counter

STOP_WORDS = {
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "but", "by", "can", "could", "did", "do", "does",
    "doing", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into",
    "is", "it", "its", "me", "more", "my", "new", "no", "not", "of", "on", "or",
    "our", "out", "over", "should", "so", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "to", "up", "use", "was", "we", "were",
    "what", "when", "where", "which", "with", "would", "you", "your",
}


def normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def slugify(value: str, fallback: str = "note") -> str:
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return value or fallback


def split_sentences(text: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?])\s+", normalize_space(text))
    return [piece.strip() for piece in pieces if piece.strip()]


def strip_markdown_metadata(text: str) -> str:
    text = re.sub(r"\A---\s.*?\s---\s*", "", text, flags=re.DOTALL)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("_"):
            continue
        if stripped.startswith("-") and "](" in stripped:
            continue
        lines.append(stripped.lstrip("- "))
    return "\n".join(lines)


def words(text: str) -> list[str]:
    return [word.lower() for word in re.findall(r"[A-Za-z][A-Za-z0-9_+-]{2,}", text)]


def keywords(text: str, limit: int = 8) -> list[str]:
    counts = Counter(word for word in words(text) if word not in STOP_WORDS)
    return [word for word, _ in counts.most_common(limit)]


def title_from_text(text: str, fallback: str = "Untitled note") -> str:
    sentences = split_sentences(text)
    if not sentences:
        return fallback
    first = sentences[0]
    first = re.sub(r"^#+\s*", "", first)
    if len(first) > 78:
        first = first[:75].rsplit(" ", 1)[0] + "..."
    return first or fallback


def summarize(text: str, max_sentences: int = 3) -> str:
    sentences = split_sentences(text)
    if not sentences:
        return "No summary available."
    selected = sentences[:max_sentences]
    return " ".join(selected)


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
