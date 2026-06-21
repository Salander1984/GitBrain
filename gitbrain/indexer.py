from __future__ import annotations

import json
import math
import os
import struct
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path

from .store import Note, list_curated_notes, read_markdown
from .text import jaccard, strip_markdown_metadata, words
from .llm import EmbeddingProvider, load_embedding_provider


INDEX_DIR = ".gitbrain"
INDEX_FILE = "index.sqlite"
JOBS_DIR = "jobs"
MAX_CHARS = 1800
OVERLAP_CHARS = 250


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    path: str
    heading: str
    text: str
    ordinal: int


@dataclass(frozen=True)
class ChunkHit:
    chunk: Chunk
    score: float
    keyword_score: float = 0.0
    vector_score: float = 0.0


def sqlite_vec_available() -> bool:
    try:
        import sqlite_vec  # type: ignore

        return bool(sqlite_vec)
    except ImportError:
        return False


def load_sqlite_vec(connection: sqlite3.Connection) -> bool:
    try:
        import sqlite_vec  # type: ignore
    except ImportError:
        return False
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.enable_load_extension(False)
    return True


def safe_index_name(kb_dir: str) -> str:
    return kb_dir.replace("\\", "/").strip("/").replace("/", "__") or "knowledge"


def index_path(repo_root: Path, kb_dir: str = "knowledge") -> Path:
    return repo_root / INDEX_DIR / safe_index_name(kb_dir) / INDEX_FILE


def jobs_dir(repo_root: Path, kb_dir: str = "knowledge") -> Path:
    path = repo_root / INDEX_DIR / safe_index_name(kb_dir) / JOBS_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def latest_job_log(repo_root: Path, kb_dir: str = "knowledge") -> Path | None:
    path = jobs_dir(repo_root, kb_dir)
    logs = sorted(path.glob("*.log"), key=lambda item: item.stat().st_mtime, reverse=True)
    return logs[0] if logs else None


def launch_index_job(repo_root: Path, kb_dir: str, curated_path: Path, use_embeddings: bool = True) -> Path:
    kb_root = repo_root / kb_dir
    rel_path = curated_path.relative_to(kb_root).as_posix()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_name = rel_path.replace("/", "__").replace("\\", "__").replace(":", "_")
    log_path = jobs_dir(repo_root, kb_dir) / f"{stamp}-{safe_name}.log"
    command = [
        sys.executable,
        "-m",
        "gitbrain.cli",
        "--repo",
        str(repo_root),
        "--kb",
        kb_dir,
        "index",
        "file",
        rel_path,
        "--log",
        str(log_path),
    ]
    if not use_embeddings:
        command.append("--no-embeddings")
    project_root = Path(__file__).resolve().parents[1]
    creationflags = 0
    if sys.platform.startswith("win"):
        creationflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    if sys.platform.startswith("win"):
        log_path.write_text("Background indexing job started.\n", encoding="utf-8")
        arg_string = " ".join(cmd_quote(arg) for arg in command[1:])
        ps_command = (
            f"Start-Process -FilePath {powershell_quote(command[0])} "
            f"-ArgumentList {powershell_quote(arg_string)} "
            f"-WorkingDirectory {powershell_quote(str(project_root))} "
            f"-RedirectStandardOutput {powershell_quote(str(log_path))} "
            f"-RedirectStandardError {powershell_quote(str(log_path.with_suffix('.err.log')))} "
            "-WindowStyle Hidden"
        )
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_command],
            cwd=project_root,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
            env=sanitized_windows_env(),
        )
        if result.returncode != 0:
            log_path.write_text(result.stderr or result.stdout or "Failed to launch background indexing job.", encoding="utf-8")
    else:
        log_file = log_path.open("w", encoding="utf-8")
        try:
            subprocess.Popen(
                command,
                cwd=project_root,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                close_fds=True,
                start_new_session=True,
            )
        finally:
            log_file.close()
    return log_path


def sanitized_windows_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if key.lower() == "path":
            env["Path"] = value
        elif key.lower() not in env:
            env[key] = value
    return env


def powershell_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def cmd_quote(value: str) -> str:
    return '"' + value.replace('"', '\\"') + '"'




def connect(repo_root: Path, kb_dir: str = "knowledge") -> sqlite3.Connection:
    path = index_path(repo_root, kb_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            path TEXT NOT NULL,
            heading TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            text TEXT NOT NULL,
            tokens_json TEXT NOT NULL,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    columns = {row[1] for row in connection.execute("PRAGMA table_info(chunks)").fetchall()}
    if "embedding_json" not in columns:
        connection.execute("ALTER TABLE chunks ADD COLUMN embedding_json TEXT")
    if "embedding_model" not in columns:
        connection.execute("ALTER TABLE chunks ADD COLUMN embedding_model TEXT")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path)")
    if load_sqlite_vec(connection):
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS vector_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chunk_vector_map (
                rowid INTEGER PRIMARY KEY,
                chunk_id TEXT UNIQUE NOT NULL
            )
            """
        )
    return connection


def vector_blob(vector: list[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)


def ensure_vector_table(connection: sqlite3.Connection, dimensions: int) -> bool:
    if dimensions <= 0 or not load_sqlite_vec(connection):
        return False
    current = connection.execute("SELECT value FROM vector_meta WHERE key = 'dimensions'").fetchone()
    if current and int(current[0]) == dimensions:
        return True
    connection.execute("DROP TABLE IF EXISTS chunk_vectors")
    connection.execute(f"CREATE VIRTUAL TABLE chunk_vectors USING vec0(embedding float[{dimensions}])")
    connection.execute("DELETE FROM chunk_vector_map")
    connection.execute(
        "INSERT OR REPLACE INTO vector_meta (key, value) VALUES ('dimensions', ?)",
        (str(dimensions),),
    )
    return True


def table_exists(connection: sqlite3.Connection, name: str) -> bool:
    row = connection.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?", (name,)).fetchone()
    return row is not None


def markdown_sections(markdown: str) -> list[tuple[str, str]]:
    body = strip_markdown_metadata(markdown)
    sections: list[tuple[str, list[str]]] = [("Document", [])]
    heading_stack: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped[level:].strip()
            if title:
                heading_stack = heading_stack[: max(level - 1, 0)]
                heading_stack.append(title)
                sections.append((" > ".join(heading_stack), []))
            continue
        if stripped:
            sections[-1][1].append(stripped)
    return [(heading, "\n".join(lines).strip()) for heading, lines in sections if "\n".join(lines).strip()]


def split_large_text(text: str, max_chars: int = MAX_CHARS, overlap_chars: int = OVERLAP_CHARS) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if boundary > start + max_chars // 2:
                end = boundary + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap_chars, 0)
    return [chunk for chunk in chunks if chunk]


def chunk_file(kb_root: Path, path: Path) -> list[Chunk]:
    rel = path.relative_to(kb_root).as_posix()
    markdown = read_markdown(path)
    chunks: list[Chunk] = []
    ordinal = 0
    for heading, section_text in markdown_sections(markdown):
        for piece in split_large_text(section_text):
            chunk_id = f"{rel}#{ordinal:04d}"
            chunks.append(Chunk(chunk_id=chunk_id, path=rel, heading=heading, text=piece, ordinal=ordinal))
            ordinal += 1
    return chunks


def provider_name(provider: EmbeddingProvider | None) -> str:
    if provider is None:
        return ""
    return provider.__class__.__name__


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(left * right for left, right in zip(a, b))
    norm_a = math.sqrt(sum(value * value for value in a))
    norm_b = math.sqrt(sum(value * value for value in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def index_curated_file(
    repo_root: Path,
    kb_dir: str,
    path: Path,
    embedding_provider: EmbeddingProvider | None = None,
    use_embeddings: bool = True,
) -> int:
    kb_root = repo_root / kb_dir
    chunks = chunk_file(kb_root, path)
    rel = path.relative_to(kb_root).as_posix()
    provider = embedding_provider if embedding_provider is not None else (load_embedding_provider() if use_embeddings else None)
    embeddings = provider.embed([chunk.text for chunk in chunks]) if provider and chunks else []
    model_name = provider_name(provider)
    connection = connect(repo_root, kb_dir)
    try:
        old_chunk_ids = [row[0] for row in connection.execute("SELECT chunk_id FROM chunks WHERE path = ?", (rel,)).fetchall()]
        if sqlite_vec_available() and old_chunk_ids and table_exists(connection, "chunk_vectors"):
            old_rowids = [row[0] for row in connection.execute(
                f"SELECT rowid FROM chunk_vector_map WHERE chunk_id IN ({','.join('?' for _ in old_chunk_ids)})",
                old_chunk_ids,
            ).fetchall()]
            connection.executemany("DELETE FROM chunk_vectors WHERE rowid = ?", [(rowid,) for rowid in old_rowids])
            connection.executemany("DELETE FROM chunk_vector_map WHERE chunk_id = ?", [(chunk_id,) for chunk_id in old_chunk_ids])
        connection.execute("DELETE FROM chunks WHERE path = ?", (rel,))
        connection.executemany(
            """
            INSERT INTO chunks (chunk_id, path, heading, ordinal, text, tokens_json, embedding_json, embedding_model)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    chunk.chunk_id,
                    chunk.path,
                    chunk.heading,
                    chunk.ordinal,
                    chunk.text,
                    json.dumps(words(chunk.text)),
                    json.dumps(embeddings[index]) if index < len(embeddings) else None,
                    model_name,
                )
                for index, chunk in enumerate(chunks)
            ],
        )
        if embeddings and ensure_vector_table(connection, len(embeddings[0])):
            for index, chunk in enumerate(chunks):
                if index >= len(embeddings):
                    continue
                cursor = connection.execute("INSERT INTO chunk_vectors (embedding) VALUES (?)", (vector_blob(embeddings[index]),))
                connection.execute(
                    "INSERT OR REPLACE INTO chunk_vector_map (rowid, chunk_id) VALUES (?, ?)",
                    (cursor.lastrowid, chunk.chunk_id),
                )
        connection.commit()
    finally:
        connection.close()
    return len(chunks)


def remove_curated_file_from_index(repo_root: Path, kb_dir: str, path: Path) -> None:
    kb_root = repo_root / kb_dir
    rel = path.relative_to(kb_root).as_posix()
    connection = connect(repo_root, kb_dir)
    try:
        old_chunk_ids = [row[0] for row in connection.execute("SELECT chunk_id FROM chunks WHERE path = ?", (rel,)).fetchall()]
        if sqlite_vec_available() and old_chunk_ids and table_exists(connection, "chunk_vectors"):
            old_rowids = [row[0] for row in connection.execute(
                f"SELECT rowid FROM chunk_vector_map WHERE chunk_id IN ({','.join('?' for _ in old_chunk_ids)})",
                old_chunk_ids,
            ).fetchall()]
            connection.executemany("DELETE FROM chunk_vectors WHERE rowid = ?", [(rowid,) for rowid in old_rowids])
            connection.executemany("DELETE FROM chunk_vector_map WHERE chunk_id = ?", [(chunk_id,) for chunk_id in old_chunk_ids])
        connection.execute("DELETE FROM chunks WHERE path = ?", (rel,))
        connection.commit()
    finally:
        connection.close()


def rebuild_index(
    repo_root: Path,
    kb_dir: str = "knowledge",
    embedding_provider: EmbeddingProvider | None = None,
    use_embeddings: bool = True,
) -> int:
    kb_root = repo_root / kb_dir
    notes = list_curated_notes(kb_root)
    connection = connect(repo_root, kb_dir)
    try:
        if sqlite_vec_available():
            if table_exists(connection, "chunk_vectors"):
                connection.execute("DELETE FROM chunk_vectors")
            if table_exists(connection, "chunk_vector_map"):
                connection.execute("DELETE FROM chunk_vector_map")
        connection.execute("DELETE FROM chunks")
        connection.commit()
    finally:
        connection.close()
    total = 0
    for note in notes:
        total += index_curated_file(repo_root, kb_dir, note.path, embedding_provider=embedding_provider, use_embeddings=use_embeddings)
    return total


def index_status(repo_root: Path, kb_dir: str = "knowledge") -> dict[str, int | str]:
    path = index_path(repo_root, kb_dir)
    if not path.exists():
        return {"path": str(path), "exists": 0, "chunks": 0, "files": 0, "embedded_chunks": 0, "vector_index_chunks": 0, "sqlite_vec": 1 if sqlite_vec_available() else 0}
    connection = connect(repo_root, kb_dir)
    try:
        chunks = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        files = connection.execute("SELECT COUNT(DISTINCT path) FROM chunks").fetchone()[0]
        embedded = connection.execute("SELECT COUNT(*) FROM chunks WHERE embedding_json IS NOT NULL").fetchone()[0]
        vector_index = 0
        if sqlite_vec_available():
            try:
                vector_index = connection.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0]
            except sqlite3.OperationalError:
                vector_index = 0
    finally:
        connection.close()
    return {
        "path": str(path),
        "exists": 1,
        "chunks": chunks,
        "files": files,
        "embedded_chunks": embedded,
        "vector_index_chunks": vector_index,
        "sqlite_vec": 1 if sqlite_vec_available() else 0,
    }


def search_chunks(
    repo_root: Path,
    question: str,
    kb_dir: str = "knowledge",
    limit: int = 8,
    embedding_provider: EmbeddingProvider | None = None,
    use_embeddings: bool = True,
) -> list[ChunkHit]:
    path = index_path(repo_root, kb_dir)
    if not path.exists():
        return []
    query_words = set(words(question))
    if not query_words:
        return []
    provider = embedding_provider if embedding_provider is not None else (load_embedding_provider() if use_embeddings else None)
    query_embedding = provider.embed([question])[0] if provider else []
    hits: list[ChunkHit] = []
    connection = connect(repo_root, kb_dir)
    try:
        if query_embedding and sqlite_vec_available():
            vec_hits = search_chunks_sqlite_vec(connection, query_embedding, query_words, limit)
            if vec_hits:
                return vec_hits
        rows = connection.execute("SELECT chunk_id, path, heading, ordinal, text, tokens_json, embedding_json FROM chunks").fetchall()
    finally:
        connection.close()
    for chunk_id, rel_path, heading, ordinal, text, tokens_json, embedding_json in rows:
        try:
            token_set = set(json.loads(tokens_json))
        except json.JSONDecodeError:
            token_set = set(words(text))
        keyword_score = jaccard(query_words, token_set)
        exact_bonus = sum(1 for word in query_words if word in text.lower()) / max(len(query_words), 1)
        keyword_score = keyword_score + (0.05 * exact_bonus)
        vector_score = 0.0
        if query_embedding and embedding_json:
            try:
                vector_score = max(cosine_similarity(query_embedding, json.loads(embedding_json)), 0.0)
            except (TypeError, ValueError, json.JSONDecodeError):
                vector_score = 0.0
        score = (0.55 * vector_score) + (0.45 * keyword_score) if query_embedding else keyword_score
        if score > 0:
            hits.append(ChunkHit(Chunk(chunk_id, rel_path, heading, text, ordinal), score, keyword_score, vector_score))
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return hits[:limit]


def search_chunks_sqlite_vec(
    connection: sqlite3.Connection,
    query_embedding: list[float],
    query_words: set[str],
    limit: int,
) -> list[ChunkHit]:
    try:
        rows = connection.execute(
            """
            SELECT c.chunk_id, c.path, c.heading, c.ordinal, c.text, c.tokens_json, v.distance
            FROM chunk_vectors v
            JOIN chunk_vector_map m ON m.rowid = v.rowid
            JOIN chunks c ON c.chunk_id = m.chunk_id
            WHERE v.embedding MATCH ?
            ORDER BY v.distance
            LIMIT ?
            """,
            (vector_blob(query_embedding), max(limit * 4, limit)),
        ).fetchall()
    except sqlite3.Error:
        return []
    hits: list[ChunkHit] = []
    for chunk_id, rel_path, heading, ordinal, text, tokens_json, distance in rows:
        try:
            token_set = set(json.loads(tokens_json))
        except json.JSONDecodeError:
            token_set = set(words(text))
        keyword_score = jaccard(query_words, token_set)
        exact_bonus = sum(1 for word in query_words if word in text.lower()) / max(len(query_words), 1)
        keyword_score = keyword_score + (0.05 * exact_bonus)
        vector_score = 1.0 / (1.0 + float(distance))
        score = (0.55 * vector_score) + (0.45 * keyword_score)
        hits.append(ChunkHit(Chunk(chunk_id, rel_path, heading, text, ordinal), score, keyword_score, vector_score))
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return hits[:limit]


def chunks_to_notes(kb_root: Path, hits: list[ChunkHit]) -> list[Note]:
    notes: list[Note] = []
    for hit in hits:
        path = kb_root / hit.chunk.path
        title = f"{path.stem.replace('-', ' ').title()} > {hit.chunk.heading}"
        body = f"# {title}\n\n{hit.chunk.text}"
        notes.append(Note(path=path, title=title, body=body, tags=[]))
    return notes
