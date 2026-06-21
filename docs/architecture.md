# GitBrain Architecture

GitBrain stores curated Markdown knowledge in a user-selected Git repository and keeps local retrieval state in `.gitbrain/`.

## Modules

- `cli.py`: command-line interface.
- `service.py`: Python API used by MCP and integrations.
- `mcp_server.py`: stdio MCP tool server.
- `ingest.py`: source capture, LLM placement, curated note writes, commits, indexing trigger.
- `edit.py`: natural-language edit planning and apply workflow.
- `qa.py`: retrieval-backed Q&A.
- `indexer.py`: Markdown chunking, SQLite, optional `sqlite-vec` vectors.
- `llm.py`: Azure OpenAI chat, embeddings, and auth.
- `store.py`: filesystem and Git helpers.

## Repository Layout

```text
knowledge/
  areas/       curated Markdown notes
  sources/     preserved source inputs
  indexes/     source/topic Markdown indexes
.gitbrain/     local config, index.sqlite, background job logs
```

`knowledge/` is committed. `.gitbrain/` is local cache/config state and is ignored except for `config.example.json`.

## LLM Contract

Azure OpenAI is mandatory for ingest planning, edits, and Q&A. CLI, service, and MCP entry points call `require_llm_provider()` before invoking core workflows. Core ingest, edit, and Q&A functions receive a concrete provider and do not run with `None`.

The LLM provider supports:

- `extract`: metadata such as title, topics, entities, decisions, action items.
- `plan_update`: `create_new`, `update_existing`, or `merge_existing` with Markdown content.
- `plan_edit`: append, update, remove, rename, move, or clarification.
- `answer`: synthesize an answer from retrieved evidence only.

Ingest prompts ask the model to reorganize details into clear Markdown without intentionally dropping concrete facts, constraints, commands, links, decisions, examples, or caveats.

## Ingest

1. Read text, file, or URL input.
2. For URLs, extract clean article text and keep the original URL in source metadata.
3. Write source Markdown under `knowledge/sources/<type>/`.
4. Ask the LLM where and how to update curated notes under `knowledge/areas/`.
5. Rebuild Markdown indexes.
6. Commit `knowledge/` when possible.
7. Index changed curated notes synchronously with `--sync-index`, otherwise in a background job.

Users can override placement with `target_area`, `target_file`, or MCP `project`.

## Retrieval And Q&A

Curated notes are chunked into SQLite. If Azure OpenAI embeddings are configured, chunks get embeddings. If `sqlite-vec` is installed, vectors are stored in a vector table; otherwise embeddings are stored as JSON and scanned in Python.

Search uses chunk retrieval first, then falls back to whole-note keyword retrieval if the chunk index is empty. The LLM answers only from retrieved evidence and returns citations. If no evidence is found, GitBrain returns an insufficient-evidence response without calling the model.

## Edits

Natural-language edits are preview-first. `--apply` is required to write. Planned paths must stay under `knowledge/areas/`; unsafe paths are rejected before writing.

Applied edits rebuild Markdown indexes, remove stale chunks for deleted/renamed files, reindex changed files, and commit when possible.
