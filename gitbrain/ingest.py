from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from .indexer import index_curated_file, launch_index_job, remove_curated_file_from_index
from .llm import KnowledgeExtraction, LlmProvider, UpdatePlan
from .store import (
    ensure_repo,
    format_source_block,
    frontmatter,
    list_curated_notes,
    read_markdown,
    run_git_commit,
    source_slug,
    unique_path,
    utc_now,
    write_markdown,
)
from .text import jaccard, keywords, slugify, words


@dataclass(frozen=True)
class IngestResult:
    source_path: Path
    curated_path: Path
    action: str
    committed: bool
    plan_reason: str = ""
    reviewed: bool = False
    indexed_chunks: int = 0
    index_error: str = ""
    index_job_log: str = ""
    merged_paths: list[Path] | None = None


class ArticleTextParser(HTMLParser):
    skip_tags = {"script", "style", "noscript", "template", "svg", "canvas", "nav", "header", "footer", "aside", "form"}
    block_tags = {
        "address",
        "article",
        "blockquote",
        "br",
        "div",
        "figcaption",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "main",
        "p",
        "pre",
        "section",
        "td",
        "th",
        "tr",
    }
    boilerplate_terms = {
        "ad",
        "ads",
        "advertisement",
        "banner",
        "breadcrumb",
        "comment",
        "cookie",
        "footer",
        "header",
        "menu",
        "modal",
        "nav",
        "newsletter",
        "promo",
        "related",
        "share",
        "sidebar",
        "social",
        "sponsor",
        "subscribe",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.article_parts: list[str] = []
        self.skip_stack: list[str] = []
        self.article_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if self.skip_stack:
            if tag in self.skip_tags:
                self.skip_stack.append(tag)
            return
        if tag in self.skip_tags or self.is_boilerplate(attrs):
            self.skip_stack.append(tag)
            return
        if tag == "article" or tag == "main":
            self.article_depth += 1
        if tag in self.block_tags:
            self.add_text("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.skip_stack:
            if tag == self.skip_stack[-1]:
                self.skip_stack.pop()
            return
        if tag in self.block_tags:
            self.add_text("\n")
        if (tag == "article" or tag == "main") and self.article_depth:
            self.article_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.skip_stack:
            return
        self.add_text(data)

    def add_text(self, text: str) -> None:
        self.parts.append(text)
        if self.article_depth:
            self.article_parts.append(text)

    def is_boilerplate(self, attrs: list[tuple[str, str | None]]) -> bool:
        for name, value in attrs:
            lower_name = name.lower()
            if lower_name == "hidden":
                return True
            if not value:
                continue
            if value.lower() in {"true", "hidden"} and lower_name == "aria-hidden":
                return True
            if lower_name not in {"class", "id", "role", "aria-label"}:
                continue
            tokens = set(re.split(r"[^a-z0-9]+", value.lower()))
            if tokens & self.boilerplate_terms:
                return True
        return False

    def readable_text(self) -> str:
        article = clean_extracted_text("".join(self.article_parts))
        if len(article.split()) >= 30:
            return article
        return clean_extracted_text("".join(self.parts))


def clean_extracted_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return drop_boilerplate_lines(text).strip()


def drop_boilerplate_lines(text: str) -> str:
    dropped_exact = {
        "like",
        "dislike",
        "learn more",
        "ai-generated summary",
    }
    result: list[str] = []
    skip_ai_summary = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if result and result[-1] != "":
                result.append("")
            continue

        normalized = line.lower().strip()
        if normalized == "ai-generated summary":
            skip_ai_summary = True
            continue
        if skip_ai_summary:
            if normalized.startswith("ai-generated content may summarize"):
                skip_ai_summary = False
            continue

        if normalized in dropped_exact:
            continue
        if re.fullmatch(r"discuss\s*\(\d+\)", normalized):
            continue
        if re.fullmatch(r"[a-z ]*/[a-z /]+", normalized) and len(normalized) <= 80:
            continue
        if re.fullmatch(r"[a-z]+[\u4e00-\u9fff]+", normalized):
            continue
        if normalized.startswith("ai-generated content may summarize"):
            continue
        result.append(line)

    while result and result[-1] == "":
        result.pop()
    return "\n".join(result)


def extract_article_text(raw: str) -> str:
    if "<" not in raw or ">" not in raw:
        return clean_extracted_text(raw)
    parser = ArticleTextParser()
    parser.feed(raw)
    parser.close()
    text = parser.readable_text()
    return text or clean_extracted_text(re.sub(r"<[^>]+>", " ", raw))


def fetch_url(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "GitBrain/0.1"})
    with urllib.request.urlopen(request, timeout=20) as response:
        raw = response.read().decode("utf-8", errors="replace")
    return extract_article_text(raw)

def find_candidate_notes(kb_root: Path, text: str, limit: int = 5) -> list:
    incoming = set(words(text))
    ranked = []
    for note in list_curated_notes(kb_root):
        ranked.append((jaccard(incoming, set(words(note.body))), note))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [note for score, note in ranked[:limit] if score > 0]


def render_source(
    title: str,
    text: str,
    source_type: str,
    source_url: str | None,
    created_at: str,
    tags: list[str] | None = None,
) -> str:
    metadata = {
        "title": title,
        "source_type": source_type,
        "source_url": source_url or "",
        "created_at": created_at,
        "tags": tags or keywords(text),
    }
    return f"{frontmatter(metadata)}\n\n# {title}\n\n{text.strip()}\n"


def normalize_heading(value: str) -> str:
    return slugify(value, "").replace("-", " ").strip()


def strip_llm_content_wrapper(content: str, title: str) -> str:
    text = content.strip()
    if text.startswith("---"):
        lines = text.splitlines()
        if len(lines) > 1:
            for index, line in enumerate(lines[1:], start=1):
                if line.strip() == "---":
                    text = "\n".join(lines[index + 1 :]).strip()
                    break

    lines = text.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and lines[0].lstrip().startswith("# "):
        heading = lines[0].lstrip()[2:].strip()
        if normalize_heading(heading) == normalize_heading(title):
            lines = lines[1:]
            while lines and (not lines[0].strip() or lines[0].strip() == "---"):
                lines = lines[1:]

    if lines and lines[0].strip().lower() == "## organized knowledge":
        lines = lines[1:]
        while lines and not lines[0].strip():
            lines = lines[1:]
    return "\n".join(lines).strip()


def render_llm_curated(extraction: KnowledgeExtraction, source_path: Path, created_at: str, content: str | None = None, curated_path: Path | None = None, title: str | None = None) -> str:
    tags = extraction.tags or extraction.topics or keywords(extraction.summary)
    note_title = title or extraction.title
    body = strip_llm_content_wrapper(content or extraction.summary, note_title)
    parts = [
        frontmatter({"title": note_title, "created_at": created_at, "updated_at": created_at, "tags": tags}),
        "",
        f"# {note_title}",
        "",
        body,
    ]
    if extraction.topics:
        parts.extend(["", "## Topics", ""])
        parts.extend(f"- {topic}" for topic in extraction.topics)
    if extraction.entities:
        parts.extend(["", "## Entities", ""])
        parts.extend(f"- {entity}" for entity in extraction.entities)
    if extraction.decisions:
        parts.extend(["", "## Decisions", ""])
        parts.extend(f"- {decision}" for decision in extraction.decisions)
    if extraction.action_items:
        parts.extend(["", "## Action Items", ""])
        parts.extend(f"- {item}" for item in extraction.action_items)
    parts.extend(["", "## Sources", "", format_source_block(source_path, extraction.title, curated_path)])
    return "\n".join(parts)


def append_llm_update(path: Path, extraction: KnowledgeExtraction, plan: UpdatePlan, source_path: Path, created_at: str, curated_path: Path | None = None) -> None:
    existing = read_markdown(path).rstrip()
    body = strip_llm_content_wrapper(plan.content or extraction.summary, extraction.title)
    addition = [
        "",
        f"## Update: {extraction.title}",
        "",
        f"_Added: {created_at}_",
        "",
        body,
        "",
        "### Source",
        "",
        format_source_block(source_path, extraction.title, curated_path),
    ]
    write_markdown(path, existing + "\n" + "\n".join(addition))


def safe_plan_path(kb_root: Path, target_path: str, fallback_title: str, fallback_area: str) -> Path:
    normalized = target_path.replace("\\", "/").strip().lstrip("/")
    if not normalized.startswith("areas/") or not normalized.endswith(".md") or ".." in Path(normalized).parts:
        area = fallback_area if fallback_area in {"decisions", "general", "people", "projects", "technical-notes"} else "general"
        return unique_path(kb_root / "areas" / area, slugify(fallback_title))
    return kb_root / normalized


def safe_user_target_file(kb_root: Path, target_file: str) -> Path:
    normalized = target_file.replace("\\", "/").strip().lstrip("/")
    if normalized.startswith("knowledge/"):
        normalized = normalized[len("knowledge/") :]
    if not normalized.endswith(".md"):
        normalized += ".md"
    parts = Path(normalized).parts
    if ".." in parts or not normalized.startswith("areas/"):
        raise ValueError("Target file must be under areas/ and cannot contain '..'.")
    return kb_root / normalized


def safe_user_target_area(kb_root: Path, target_area: str, title: str) -> Path:
    normalized = target_area.replace("\\", "/").strip().strip("/")
    if normalized.startswith("knowledge/"):
        normalized = normalized[len("knowledge/") :]
    if normalized.startswith("areas/"):
        normalized = normalized[len("areas/") :]
    parts = Path(normalized).parts
    if not normalized or ".." in parts:
        raise ValueError("Target area cannot be empty or contain '..'.")
    return unique_path(kb_root / "areas" / normalized, slugify(title))


def safe_merge_paths(kb_root: Path, paths: list[str], candidate_paths: dict[str, Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[str] = set()
    for value in paths:
        normalized = value.replace("\\", "/").strip().lstrip("/")
        if normalized in candidate_paths and normalized not in seen:
            result.append(candidate_paths[normalized])
            seen.add(normalized)
    return result


def render_merged_curated(
    extraction: KnowledgeExtraction,
    plan: UpdatePlan,
    source_path: Path,
    created_at: str,
    target_path: Path,
    kb_root: Path,
    merged_paths: list[Path],
) -> str:
    title = plan.title or extraction.title
    tags = extraction.tags or extraction.topics or keywords(plan.content or extraction.summary)
    body = strip_llm_content_wrapper(plan.content or extraction.summary, title)
    parts = [
        frontmatter({"title": title, "created_at": created_at, "updated_at": created_at, "tags": tags}),
        "",
        f"# {title}",
        "",
        body,
        "",
        "## Consolidated Notes",
        "",
    ]
    for merged in merged_paths:
        parts.append(f"- {merged.relative_to(kb_root).as_posix()}")
    if extraction.topics:
        parts.extend(["", "## Topics", ""])
        parts.extend(f"- {topic}" for topic in extraction.topics)
    if extraction.decisions:
        parts.extend(["", "## Decisions", ""])
        parts.extend(f"- {decision}" for decision in extraction.decisions)
    if extraction.action_items:
        parts.extend(["", "## Action Items", ""])
        parts.extend(f"- {item}" for item in extraction.action_items)
    rel_target = target_path.relative_to(kb_root)
    parts.extend(["", "## Sources", "", format_source_block(source_path, extraction.title, rel_target)])
    return "\n".join(parts)


def apply_user_target(
    kb_root: Path,
    extraction: KnowledgeExtraction,
    plan: UpdatePlan,
    target_path: Path,
    action: str,
    target_area: str | None,
    target_file: str | None,
) -> tuple[UpdatePlan, Path, str]:
    if target_file:
        user_path = safe_user_target_file(kb_root, target_file)
        user_action = "updated" if user_path.exists() else "created"
        plan_action = "update_existing" if user_path.exists() else "create_new"
        return UpdatePlan(plan_action, user_path.relative_to(kb_root).as_posix(), "User-specified target file.", plan.content), user_path, user_action
    if target_area:
        user_path = safe_user_target_area(kb_root, target_area, extraction.title)
        return UpdatePlan("create_new", user_path.relative_to(kb_root).as_posix(), "User-specified target area.", plan.content), user_path, "created"
    return plan, target_path, action


def build_plan_preview(action: str, target_path: Path, reason: str, content: str) -> str:
    return "\n".join(
        [
            "Review mode: no source or curated files were written.",
            f"Action: {action}",
            f"Target: {target_path}",
            f"Reason: {reason}",
            "",
            "Planned content:",
            content,
        ]
    )


def llm_ingest_plan(
    kb_root: Path,
    text: str,
    source_title: str | None,
    provider: LlmProvider,
) -> tuple[KnowledgeExtraction, UpdatePlan, Path, str]:
    extraction = provider.extract(text, source_title)
    candidates = find_candidate_notes(kb_root, text)
    plan = provider.plan_update(extraction, text, candidates, kb_root)
    candidate_paths = {note.path.relative_to(kb_root).as_posix(): note.path for note in candidates}

    normalized_target = plan.target_path.replace("\\", "/").strip().lstrip("/")
    if plan.action == "update_existing" and normalized_target in candidate_paths:
        plan = UpdatePlan(plan.action, normalized_target, plan.reason, plan.content, title=plan.title)
        return extraction, plan, candidate_paths[normalized_target], "updated"

    if plan.action == "merge_existing":
        merge_paths = safe_merge_paths(kb_root, plan.merge_paths, candidate_paths)
        if len(merge_paths) >= 2:
            valid_new_target = normalized_target.startswith("areas/") and normalized_target.endswith(".md") and ".." not in Path(normalized_target).parts
            if normalized_target in candidate_paths or valid_new_target:
                target = kb_root / normalized_target
            else:
                area = extraction.suggested_area if extraction.suggested_area in {"decisions", "general", "people", "projects", "technical-notes"} else "general"
                target = kb_root / "areas" / area / f"{slugify(plan.title or extraction.title)}.md"
            if target.exists() and target not in merge_paths:
                target = unique_path(target.parent, target.stem)
            plan = UpdatePlan(
                "merge_existing",
                target.relative_to(kb_root).as_posix(),
                plan.reason,
                plan.content,
                [path.relative_to(kb_root).as_posix() for path in merge_paths],
                plan.title,
            )
            return extraction, plan, target, "merged"

    target = safe_plan_path(kb_root, normalized_target, extraction.title, extraction.suggested_area)
    plan = UpdatePlan("create_new", target.relative_to(kb_root).as_posix(), plan.reason, plan.content, title=plan.title)
    if target.exists():
        target = unique_path(target.parent, target.stem)
    return extraction, plan, target, "created"

def try_index_curated_file(repo_root: Path, kb_dir: str, path: Path, use_embeddings: bool) -> tuple[int, str]:
    try:
        return index_curated_file(repo_root, kb_dir, path, use_embeddings=use_embeddings), ""
    except Exception as error:
        return 0, str(error)


def rebuild_indexes(kb_root: Path) -> None:
    notes = sorted(list_curated_notes(kb_root), key=lambda note: note.title.lower())
    topic_lines = ["# Topic Index", ""]
    for note in notes:
        rel = note.path.relative_to(kb_root).as_posix()
        tag_text = ", ".join(note.tags[:6])
        topic_lines.append(f"- [{note.title}](../{rel}) - {tag_text}")
    write_markdown(kb_root / "indexes" / "topic-index.md", "\n".join(topic_lines))

    sources = sorted((kb_root / "sources").rglob("*.md")) if (kb_root / "sources").exists() else []
    source_lines = ["# Source Index", ""]
    for source in sources:
        rel = source.relative_to(kb_root).as_posix()
        source_lines.append(f"- [{source.stem}](../{rel})")
    write_markdown(kb_root / "indexes" / "source-index.md", "\n".join(source_lines))


def ingest_text(
    repo_root: Path,
    text: str,
    *,
    llm_provider: LlmProvider,
    source_type: str = "pasted",
    source_title: str | None = None,
    source_url: str | None = None,
    kb_dir: str = "knowledge",
    commit: bool = True,
    review: bool = False,
    use_embeddings: bool = True,
    async_index: bool = True,
    target_area: str | None = None,
    target_file: str | None = None,
) -> IngestResult:
    kb_root = repo_root / kb_dir
    ensure_repo(kb_root)
    created_at = utc_now()

    extraction, plan, target_path, action = llm_ingest_plan(kb_root, text, source_title, llm_provider)
    plan, target_path, action = apply_user_target(kb_root, extraction, plan, target_path, action, target_area, target_file)
    title = extraction.title
    tags = extraction.tags or keywords(text)
    source_path = unique_path(kb_root / "sources" / source_type, source_slug(title, created_at))
    if review:
        preview = build_plan_preview(action, target_path, plan.reason, plan.content or extraction.summary)
        return IngestResult(source_path=source_path, curated_path=target_path, action=preview, committed=False, plan_reason=plan.reason, reviewed=True, merged_paths=[kb_root / path for path in plan.merge_paths] if plan.merge_paths else None)
    write_markdown(source_path, render_source(title, text, source_type, source_url, created_at, tags))
    rel_source = source_path.relative_to(kb_root)
    merged_paths = [kb_root / path for path in plan.merge_paths] if action == "merged" else []
    if action == "updated":
        append_llm_update(target_path, extraction, plan, rel_source, created_at, target_path.relative_to(kb_root))
    elif action == "merged":
        write_markdown(target_path, render_merged_curated(extraction, plan, rel_source, created_at, target_path, kb_root, merged_paths))
        for merged_path in merged_paths:
            if merged_path != target_path and merged_path.exists():
                merged_path.unlink()
                remove_curated_file_from_index(repo_root, kb_dir, merged_path)
    else:
        write_markdown(target_path, render_llm_curated(extraction, rel_source, created_at, plan.content or None, target_path.relative_to(kb_root), plan.title or None))

    rebuild_indexes(kb_root)
    committed = run_git_commit(repo_root, f"Ingest knowledge: {title}", kb_dir) if commit else False
    indexed_chunks = 0
    index_error = ""
    index_job_log = ""
    if async_index:
        try:
            index_job_log = str(launch_index_job(repo_root, kb_dir, target_path, use_embeddings))
        except Exception as error:
            index_error = str(error)
    else:
        indexed_chunks, index_error = try_index_curated_file(repo_root, kb_dir, target_path, use_embeddings)
    return IngestResult(
        source_path=source_path,
        curated_path=target_path,
        action=action,
        committed=committed,
        plan_reason=plan.reason,
        indexed_chunks=indexed_chunks,
        index_error=index_error,
        index_job_log=index_job_log,
        merged_paths=merged_paths or None,
    )
