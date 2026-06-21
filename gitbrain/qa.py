from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .indexer import chunks_to_notes, search_chunks
from .llm import LlmProvider
from .store import list_curated_notes
from .text import jaccard, words


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Path]


def answer_question(
    repo_root: Path,
    question: str,
    *,
    llm_provider: LlmProvider,
    kb_dir: str = "knowledge",
    limit: int = 4,
    use_embeddings: bool = True,
) -> Answer:
    kb_root = repo_root / kb_dir
    chunk_hits = search_chunks(repo_root, question, kb_dir=kb_dir, limit=max(limit * 2, 8), use_embeddings=use_embeddings)
    if chunk_hits:
        evidence = chunks_to_notes(kb_root, chunk_hits[:limit])
        llm_answer = llm_provider.answer(question, evidence, kb_root)
        citation_paths: list[Path] = []
        evidence_by_rel = {note.path.relative_to(kb_root).as_posix(): note.path for note in evidence}
        for citation in llm_answer.citations:
            citation_path = citation.split("#", 1)[0]
            if citation_path in evidence_by_rel:
                citation_paths.append(evidence_by_rel[citation_path])
        return Answer(llm_answer.answer, citation_paths)

    query_words = set(words(question))
    ranked = []
    for note in list_curated_notes(kb_root):
        score = jaccard(query_words, set(words(note.body)))
        if score > 0:
            ranked.append((score, note))
    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = ranked[:limit]
    if not selected:
        return Answer("I could not find enough evidence in the knowledge base to answer that.", [])

    evidence = [note for _, note in selected]
    llm_answer = llm_provider.answer(question, evidence, kb_root)
    citation_paths: list[Path] = []
    evidence_by_rel = {note.path.relative_to(kb_root).as_posix(): note.path for note in evidence}
    for citation in llm_answer.citations:
        if citation in evidence_by_rel:
            citation_paths.append(evidence_by_rel[citation])
    return Answer(llm_answer.answer, citation_paths)
