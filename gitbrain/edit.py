from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .indexer import index_curated_file, launch_index_job, remove_curated_file_from_index
from .ingest import rebuild_indexes
from .llm import EditPlan, LlmProvider
from .store import Note, ensure_repo, list_curated_notes, read_markdown, run_git_commit, write_markdown
from .text import jaccard, words


ALLOWED_EDIT_OPERATIONS = {
    "append_section",
    "update_section",
    "remove_section",
    "remove_file",
    "rename_file",
    "move_file",
    "needs_clarification",
}


@dataclass(frozen=True)
class EditResult:
    plan: EditPlan
    applied: bool
    committed: bool
    changed_paths: list[Path]
    index_job_logs: list[str]
    indexed_chunks: int = 0
    index_error: str = ""


def find_edit_candidates(kb_root: Path, instruction: str, limit: int = 8) -> list[Note]:
    notes = list_curated_notes(kb_root)
    if len(notes) <= limit:
        return notes
    instruction_words = set(words(instruction))
    ranked = [(jaccard(instruction_words, set(words(note.title + "\n" + note.body))), note) for note in notes]
    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = [note for score, note in ranked[:limit] if score > 0]
    return selected or [note for _, note in ranked[:limit]]


def safe_edit_path(kb_root: Path, target_path: str, *, must_exist: bool = False) -> Path:
    normalized = target_path.replace("\\", "/").strip().lstrip("/")
    if normalized.startswith("knowledge/"):
        normalized = normalized[len("knowledge/") :]
    if normalized and not normalized.endswith(".md"):
        normalized += ".md"
    parts = Path(normalized).parts
    if not normalized or ".." in parts or not normalized.startswith("areas/"):
        raise ValueError("Edit target must be under areas/ and cannot contain '..'.")
    path = kb_root / normalized
    try:
        path.resolve().relative_to((kb_root / "areas").resolve())
    except ValueError as error:
        raise ValueError("Edit target must stay under the knowledge areas directory.") from error
    if must_exist and not path.exists():
        raise FileNotFoundError(path)
    return path


def normalize_edit_plan(kb_root: Path, plan: EditPlan) -> EditPlan:
    operation = plan.operation.strip()
    if operation not in ALLOWED_EDIT_OPERATIONS:
        operation = "needs_clarification"
    if operation == "needs_clarification":
        return EditPlan(operation, "", plan.reason or "The edit request needs clarification.", plan.heading, plan.content, plan.new_path)

    target = safe_edit_path(kb_root, plan.target_path, must_exist=operation != "append_section")
    target_rel = target.relative_to(kb_root).as_posix()
    new_rel = ""
    if operation in {"rename_file", "move_file"}:
        new_path = safe_edit_path(kb_root, plan.new_path)
        new_rel = new_path.relative_to(kb_root).as_posix()
    return EditPlan(operation, target_rel, plan.reason, plan.heading, plan.content, new_rel)


def format_edit_preview(plan: EditPlan) -> str:
    lines = [
        "Planned edit:",
        f"Operation: {plan.operation}",
    ]
    if plan.target_path:
        lines.append(f"Target: {plan.target_path}")
    if plan.new_path:
        lines.append(f"New path: {plan.new_path}")
    if plan.heading:
        lines.append(f"Heading: {plan.heading}")
    if plan.reason:
        lines.append(f"Reason: {plan.reason}")
    if plan.content:
        lines.extend(["", "Planned content:", plan.content])
    lines.extend(["", "Run again with --apply to make this change."])
    return "\n".join(lines)


def append_section(markdown: str, heading: str, content: str) -> str:
    existing = markdown.rstrip()
    body = content.strip()
    heading = heading.strip()
    if not body:
        raise ValueError("append_section requires content.")
    if heading:
        heading_line = heading if heading.lstrip().startswith("#") else f"## {heading}"
        addition = f"{heading_line}\n\n{body}"
    else:
        addition = body
    return f"{existing}\n\n{addition}\n"


def remove_markdown_section(markdown: str, heading: str) -> str:
    lines = markdown.splitlines()
    target = heading.strip().casefold()
    start = -1
    level = 0
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("#"):
            continue
        current_level = len(stripped) - len(stripped.lstrip("#"))
        title = stripped[current_level:].strip().casefold()
        if title == target:
            start = index
            level = current_level
            break
    if start == -1:
        return markdown
    end = len(lines)
    for index in range(start + 1, len(lines)):
        stripped = lines[index].strip()
        if stripped.startswith("#"):
            current_level = len(stripped) - len(stripped.lstrip("#"))
            if current_level <= level:
                end = index
                break
    remaining = lines[:start] + lines[end:]
    return "\n".join(remaining).strip() + "\n"


def update_markdown_section(markdown: str, heading: str, content: str) -> str:
    lines = markdown.splitlines()
    target = heading.strip().casefold()
    replacement = content.strip()
    if not target:
        raise ValueError("update_section requires a heading.")
    if not replacement:
        raise ValueError("update_section requires replacement content.")
    start = -1
    level = 0
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("#"):
            continue
        current_level = len(stripped) - len(stripped.lstrip("#"))
        title = stripped[current_level:].strip().casefold()
        if title == target:
            start = index
            level = current_level
            break
    if start == -1:
        return markdown
    end = len(lines)
    for index in range(start + 1, len(lines)):
        stripped = lines[index].strip()
        if stripped.startswith("#"):
            current_level = len(stripped) - len(stripped.lstrip("#"))
            if current_level <= level:
                end = index
                break
    updated = lines[: start + 1] + ["", replacement, ""] + lines[end:]
    return "\n".join(updated).strip() + "\n"


def plan_natural_language_edit(
    repo_root: Path,
    kb_dir: str,
    instruction: str,
    provider: LlmProvider,
    top_k: int = 8,
) -> EditPlan:
    kb_root = repo_root / kb_dir
    ensure_repo(kb_root)
    candidates = find_edit_candidates(kb_root, instruction, top_k)
    return normalize_edit_plan(kb_root, provider.plan_edit(instruction, candidates, kb_root))


def apply_natural_language_edit(
    repo_root: Path,
    kb_dir: str,
    instruction: str,
    provider: LlmProvider,
    apply: bool = False,
    commit: bool = True,
    top_k: int = 8,
    use_embeddings: bool = True,
    async_index: bool = True,
) -> EditResult:
    kb_root = repo_root / kb_dir
    plan = plan_natural_language_edit(repo_root, kb_dir, instruction, provider, top_k)
    if not apply or plan.operation == "needs_clarification":
        return EditResult(plan=plan, applied=False, committed=False, changed_paths=[], index_job_logs=[])

    changed_paths: list[Path] = []
    removed_paths: list[Path] = []
    index_paths: list[Path] = []
    target = safe_edit_path(kb_root, plan.target_path, must_exist=plan.operation != "append_section")

    if plan.operation == "append_section":
        if not target.exists():
            raise FileNotFoundError(target)
        write_markdown(target, append_section(read_markdown(target), plan.heading, plan.content))
        changed_paths.append(target)
        index_paths.append(target)
    elif plan.operation == "update_section":
        original = read_markdown(target)
        updated = update_markdown_section(original, plan.heading, plan.content)
        if updated == original:
            raise ValueError(f"Heading not found: {plan.heading}")
        write_markdown(target, updated)
        changed_paths.append(target)
        index_paths.append(target)
    elif plan.operation == "remove_section":
        original = read_markdown(target)
        updated = remove_markdown_section(original, plan.heading)
        if updated == original:
            raise ValueError(f"Heading not found: {plan.heading}")
        write_markdown(target, updated)
        changed_paths.append(target)
        index_paths.append(target)
    elif plan.operation == "remove_file":
        target.unlink()
        changed_paths.append(target)
        removed_paths.append(target)
    elif plan.operation in {"rename_file", "move_file"}:
        new_path = safe_edit_path(kb_root, plan.new_path)
        if new_path.exists():
            raise FileExistsError(new_path)
        new_path.parent.mkdir(parents=True, exist_ok=True)
        target.rename(new_path)
        changed_paths.extend([target, new_path])
        removed_paths.append(target)
        index_paths.append(new_path)
    else:
        raise ValueError(f"Unsupported edit operation: {plan.operation}")

    for removed in removed_paths:
        remove_curated_file_from_index(repo_root, kb_dir, removed)
    rebuild_indexes(kb_root)
    committed = run_git_commit(repo_root, f"Edit knowledge: {plan.operation}", kb_dir) if commit else False

    index_job_logs: list[str] = []
    indexed_chunks = 0
    index_error = ""
    for path in index_paths:
        remove_curated_file_from_index(repo_root, kb_dir, path)
        if async_index:
            try:
                index_job_logs.append(str(launch_index_job(repo_root, kb_dir, path, use_embeddings)))
            except Exception as error:
                index_error = str(error)
        else:
            try:
                indexed_chunks += index_curated_file(repo_root, kb_dir, path, use_embeddings=use_embeddings)
            except Exception as error:
                index_error = str(error)
    return EditResult(plan=plan, applied=True, committed=committed, changed_paths=changed_paths, index_job_logs=index_job_logs, indexed_chunks=indexed_chunks, index_error=index_error)
