from __future__ import annotations

import datetime as dt
import posixpath
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .text import keywords, normalize_space, slugify


@dataclass(frozen=True)
class Note:
    path: Path
    title: str
    body: str
    tags: list[str]


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def ensure_repo(kb_root: Path) -> None:
    for subdir in [
        "areas/projects",
        "areas/people",
        "areas/decisions",
        "areas/technical-notes",
        "areas/general",
        "sources/pasted",
        "sources/files",
        "sources/web",
        "sources/outlook",
        "sources/teams",
        "indexes",
    ]:
        (kb_root / subdir).mkdir(parents=True, exist_ok=True)


def ensure_git_repo(repo_root: Path) -> bool:
    repo_root.mkdir(parents=True, exist_ok=True)
    git_dir = repo_root / ".git"
    if git_dir.exists():
        return False
    result = subprocess.run(["git", "init"], cwd=repo_root, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "git init failed")
    return True


def set_git_remote(repo_root: Path, remote_url: str, name: str = "origin") -> None:
    existing = subprocess.run(["git", "remote", "get-url", name], cwd=repo_root, check=False, capture_output=True, text=True)
    if existing.returncode == 0:
        result = subprocess.run(["git", "remote", "set-url", name, remote_url], cwd=repo_root, check=False, capture_output=True, text=True)
    else:
        result = subprocess.run(["git", "remote", "add", name, remote_url], cwd=repo_root, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"failed to configure git remote {name}")


def get_git_remote(repo_root: Path, name: str = "origin") -> str:
    result = subprocess.run(["git", "remote", "get-url", name], cwd=repo_root, check=False, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def frontmatter(metadata: dict[str, object]) -> str:
    lines = ["---"]
    for key, value in metadata.items():
        if isinstance(value, list):
            rendered = ", ".join(str(item) for item in value)
            lines.append(f"{key}: [{rendered}]")
        else:
            rendered = str(value).replace('"', '\\"')
            lines.append(f'{key}: "{rendered}"')
    lines.append("---")
    return "\n".join(lines)


def read_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_markdown(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip() + "\n", encoding="utf-8")


def list_curated_notes(kb_root: Path) -> list[Note]:
    notes: list[Note] = []
    areas = kb_root / "areas"
    if not areas.exists():
        return notes
    for path in areas.rglob("*.md"):
        text = read_markdown(path)
        title = path.stem.replace("-", " ").title()
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        notes.append(Note(path=path, title=title, body=text, tags=keywords(text, 12)))
    return notes


def unique_path(base_dir: Path, slug: str) -> Path:
    candidate = base_dir / f"{slug}.md"
    index = 2
    while candidate.exists():
        candidate = base_dir / f"{slug}-{index}.md"
        index += 1
    return candidate


def run_git_commit(repo_root: Path, message: str, pathspec: str = "knowledge") -> bool:
    git_dir = repo_root / ".git"
    if not git_dir.exists():
        return False
    subprocess.run(["git", "add", pathspec], cwd=repo_root, check=False, capture_output=True, text=True)
    result = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo_root, check=False)
    if result.returncode == 0:
        return False
    commit = subprocess.run(["git", "commit", "-m", message], cwd=repo_root, check=False, capture_output=True, text=True)
    return commit.returncode == 0


def format_source_block(source_path: Path, source_title: str, curated_path: Path | None = None) -> str:
    rel = source_path.as_posix()
    if curated_path is not None:
        rel = posixpath.relpath(rel, start=curated_path.parent.as_posix())
    else:
        rel = f"../../{rel}"
    return f"- [{normalize_space(source_title)}]({rel})"


def source_slug(title: str, created_at: str) -> str:
    day = created_at[:10]
    return f"{day}-{slugify(title)}"
