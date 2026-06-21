from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import load_config, redacted_config_dict, resolve_config
from .edit import apply_natural_language_edit, format_edit_preview
from .indexer import index_status, rebuild_index
from .ingest import fetch_url, ingest_text
from .llm import require_llm_provider
from .qa import answer_question
from .store import get_git_remote
from .text import slugify


def target(workspace_root: Path | None = None, repo: str | None = None, kb: str | None = None):
    return resolve_config(workspace_root or Path.cwd(), repo, kb)


def config_show(workspace_root: Path | None = None) -> dict[str, Any]:
    root = workspace_root or Path.cwd()
    config = load_config(root)
    if not config:
        config = resolve_config(root)
    return redacted_config_dict(config)


def repo_show(workspace_root: Path | None = None, repo: str | None = None, kb: str | None = None) -> dict[str, Any]:
    resolved = target(workspace_root, repo, kb)
    remote = get_git_remote(resolved.repo_root)
    return {
        "repo_root": str(resolved.repo_root),
        "kb_dir": resolved.kb_dir,
        "knowledge_root": str(resolved.repo_root / resolved.kb_dir),
        "remote": remote,
    }


def project_to_target_area(project: str | None) -> str | None:
    if not project or not project.strip():
        return None
    value = project.strip().strip("/\\")
    lower = value.lower()
    if lower.startswith("project "):
        value = value[8:].strip()
    if lower.endswith(" project"):
        value = value[:-8].strip()
    slug = slugify(value)
    if not slug:
        raise ValueError("Project name cannot be empty.")
    return f"projects/{slug}"


def resolve_placement(target_area: str | None, target_file: str | None, project: str | None) -> str | None:
    project_area = project_to_target_area(project)
    if project_area and target_file:
        raise ValueError("Use only one of project or target_file.")
    if project_area and target_area:
        raise ValueError("Use only one of project or target_area.")
    return project_area or target_area


def ingest_text_tool(
    text: str,
    title: str | None = None,
    source_type: str = "pasted",
    source_url: str | None = None,
    target_area: str | None = None,
    target_file: str | None = None,
    project: str | None = None,
    review: bool = False,
    no_commit: bool = False,
    no_embeddings: bool = False,
    sync_index: bool = False,
    workspace_root: Path | None = None,
    repo: str | None = None,
    kb: str | None = None,
) -> dict[str, Any]:
    resolved = target(workspace_root, repo, kb)
    provider = require_llm_provider(workspace_root or Path.cwd(), "GitBrain ingest")
    resolved_target_area = resolve_placement(target_area, target_file, project)
    result = ingest_text(
        repo_root=resolved.repo_root,
        text=text,
        source_type=source_type,
        source_title=title,
        source_url=source_url,
        kb_dir=resolved.kb_dir,
        commit=not no_commit,
        review=review,
        llm_provider=provider,
        use_embeddings=not no_embeddings,
        async_index=not sync_index,
        target_area=resolved_target_area,
        target_file=target_file,
    )
    return {
        "action": result.action,
        "reviewed": result.reviewed,
        "source_path": str(result.source_path),
        "curated_path": str(result.curated_path),
        "committed": result.committed,
        "plan_reason": result.plan_reason,
        "indexed_chunks": result.indexed_chunks,
        "index_error": result.index_error,
        "index_job_log": result.index_job_log,
        "merged_paths": [str(path) for path in (result.merged_paths or [])],
        "target_area": resolved_target_area or "",
    }


def ingest_file_tool(
    path: str,
    title: str | None = None,
    source_type: str = "files",
    target_area: str | None = None,
    target_file: str | None = None,
    project: str | None = None,
    review: bool = False,
    no_commit: bool = False,
    no_embeddings: bool = False,
    sync_index: bool = False,
    workspace_root: Path | None = None,
    repo: str | None = None,
    kb: str | None = None,
) -> dict[str, Any]:
    file_path = Path(path).expanduser()
    text = file_path.read_text(encoding="utf-8")
    return ingest_text_tool(
        text=text,
        title=title,
        source_type=source_type,
        target_area=target_area,
        target_file=target_file,
        project=project,
        review=review,
        no_commit=no_commit,
        no_embeddings=no_embeddings,
        sync_index=sync_index,
        workspace_root=workspace_root,
        repo=repo,
        kb=kb,
    )


def ingest_url_tool(
    url: str,
    title: str | None = None,
    target_area: str | None = None,
    target_file: str | None = None,
    project: str | None = None,
    review: bool = False,
    no_commit: bool = False,
    no_embeddings: bool = False,
    sync_index: bool = False,
    workspace_root: Path | None = None,
    repo: str | None = None,
    kb: str | None = None,
) -> dict[str, Any]:
    return ingest_text_tool(
        text=fetch_url(url),
        title=title,
        source_type="web",
        source_url=url,
        target_area=target_area,
        target_file=target_file,
        project=project,
        review=review,
        no_commit=no_commit,
        no_embeddings=no_embeddings,
        sync_index=sync_index,
        workspace_root=workspace_root,
        repo=repo,
        kb=kb,
    )


def ask_tool(
    question: str,
    no_embeddings: bool = False,
    workspace_root: Path | None = None,
    repo: str | None = None,
    kb: str | None = None,
) -> dict[str, Any]:
    resolved = target(workspace_root, repo, kb)
    provider = require_llm_provider(workspace_root or Path.cwd(), "GitBrain Q&A")
    answer = answer_question(
        repo_root=resolved.repo_root,
        question=question,
        kb_dir=resolved.kb_dir,
        llm_provider=provider,
        use_embeddings=not no_embeddings,
    )
    return {"answer": answer.text, "citations": [str(path) for path in answer.citations]}


def edit_tool(
    instruction: str,
    apply: bool = False,
    top_k: int = 8,
    no_commit: bool = False,
    no_embeddings: bool = False,
    sync_index: bool = False,
    workspace_root: Path | None = None,
    repo: str | None = None,
    kb: str | None = None,
) -> dict[str, Any]:
    resolved = target(workspace_root, repo, kb)
    provider = require_llm_provider(workspace_root or Path.cwd(), "GitBrain edit")
    result = apply_natural_language_edit(
        repo_root=resolved.repo_root,
        kb_dir=resolved.kb_dir,
        instruction=instruction,
        provider=provider,
        apply=apply,
        commit=not no_commit,
        top_k=top_k,
        use_embeddings=not no_embeddings,
        async_index=not sync_index,
    )
    response = {
        "operation": result.plan.operation,
        "target_path": result.plan.target_path,
        "new_path": result.plan.new_path,
        "heading": result.plan.heading,
        "reason": result.plan.reason,
        "content": result.plan.content,
        "applied": result.applied,
        "committed": result.committed,
        "changed_paths": [str(path) for path in result.changed_paths],
        "index_job_logs": result.index_job_logs,
        "indexed_chunks": result.indexed_chunks,
        "index_error": result.index_error,
    }
    if not result.applied:
        response["preview"] = format_edit_preview(result.plan)
    return response


def index_status_tool(workspace_root: Path | None = None, repo: str | None = None, kb: str | None = None) -> dict[str, Any]:
    resolved = target(workspace_root, repo, kb)
    return dict(index_status(resolved.repo_root, resolved.kb_dir))


def index_rebuild_tool(
    no_embeddings: bool = False,
    workspace_root: Path | None = None,
    repo: str | None = None,
    kb: str | None = None,
) -> dict[str, Any]:
    resolved = target(workspace_root, repo, kb)
    count = rebuild_index(resolved.repo_root, resolved.kb_dir, use_embeddings=not no_embeddings)
    return {"chunks": count, "repo_root": str(resolved.repo_root), "kb_dir": resolved.kb_dir}


def json_text(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False)
