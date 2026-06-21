# GitBrain

Have you ever started a new project and immediately got flooded with information?

Your manager sends documents, teammates share wiki pages, you find useful links, and then there are meeting notes, emails, and chat threads.

At first, you save everything into a read-later list. But the list only gets longer. Then someone asks a question, and you know the perfect document exists somewhere, but you cannot find it.

The same thing happens with AI agents. Before they can help, you still need to collect context, summarize decisions, and explain what changed.

I used to love well-maintained project documents: clear structure, useful references, and enough context to understand the whole project from top to bottom. But documents like that take real effort to maintain.

Thanks to AI, these problems are getting even harder.

But maybe AI can also be part of the solution.

GitBrain is built around this idea: **use AI to fight the chaos created by AI**.

It turns scattered project information into a **structured, source-traceable Markdown knowledge base**. It preserves original sources, reorganizes useful knowledge into human-readable documents without intentionally dropping details, keeps everything **Git-backed**, and makes the knowledge **searchable with citations**.

**For humans, GitBrain helps you quickly find the right document**, answer questions with confidence, review decisions, and understand project status without digging through scattered links.

**For AI agents, GitBrain becomes a project memory layer**. Instead of starting every conversation by re-explaining the background, latest decisions, open issues, and design constraints, the agent can read the same structured knowledge base and retrieve grounded context with citations.

## Local Setup

GitBrain has no required third-party Python packages in this version.

Prerequisites:

- Python 3.10 or newer.
- Git, if you want automatic ingest commits.
- Azure OpenAI credentials for LLM extraction, update planning, answer synthesis, and semantic embeddings.
- Optional: `sqlite-vec` for a dedicated local vector index. Without it, GitBrain stores embeddings as JSON in SQLite and scans them in Python.

```powershell
# Check Python and SQLite support
python --version
python -c "import sqlite3; print(sqlite3.sqlite_version)"

# Install sqlite-vec
python -m pip install sqlite-vec

# Create a local config file with defaults
python -m gitbrain.cli config init

# Show config with secrets redacted
python -m gitbrain.cli config show

# Configure the knowledge repository.
python -m gitbrain.cli repo use C:\path\to\existing-knowledge-repo  # point to an existing repo
python -m gitbrain.cli repo create C:\path\to\new-knowledge-repo    # create a new repo
```

To verify everything works locally:

```powershell
python -m unittest discover -s tests
python -m gitbrain.cli ingest --text "GitBrain keeps knowledge in Markdown and indexes it locally." --title "Setup Smoke"
python -m gitbrain.cli index status
python -m gitbrain.cli ask "What does GitBrain index?"
```

## Quick Start

```powershell
python -m gitbrain.cli repo create C:\path\to\new-knowledge-repo
python -m gitbrain.cli ingest --text "GitBrain stores durable knowledge in Markdown and answers questions with citations." --title "GitBrain MVP"
python -m gitbrain.cli ask "What does GitBrain store?"
```

## Azure OpenAI Configuration

Store Azure OpenAI settings in `.gitbrain/config.json`:

```powershell
python -m gitbrain.cli config set-azure `
  --endpoint "https://<resource-name>.openai.azure.com" `
  --api-key "<api-key>" `
  --auth-method "api_key" `
  --chat-deployment "<chat-deployment-name>" `
  --embedding-deployment "<embedding-deployment-name>" `
  --api-version "2024-10-21"
```

For Azure RBAC / Microsoft account authentication, login with Azure CLI and set `auth_method` to `azure_ad`:

```powershell
az login
python -m gitbrain.cli config set-azure `
  --endpoint "https://<resource-name>.openai.azure.com" `
  --auth-method "azure_ad" `
  --chat-deployment "<chat-deployment-name>" `
  --embedding-deployment "<embedding-deployment-name>"
```

## Knowledge Base Layout

```text
knowledge/
  areas/
    decisions/
    general/
    people/
    projects/
    technical-notes/
  sources/
    files/
    outlook/
    pasted/
    teams/
    web/
  indexes/
    source-index.md
    topic-index.md
```

## MCP Agent Integration

GitBrain can run as a local MCP server so AI agents can call it as tools instead of shelling out to the CLI. The server uses stdio and has no extra Python package dependency.

Start it manually for a smoke test:

```powershell
python -m gitbrain.mcp_server
```

If GitBrain is installed as a package, the console script is also available:

```powershell
gitbrain-mcp
```

Example MCP server configuration for an agent that accepts command/args JSON:

```json
{
  "mcpServers": {
    "gitbrain": {
      "command": "python",
      "args": ["-m", "gitbrain.mcp_server"],
      "cwd": "C:\\path\\to\\GitBrain"
    }
  }
}
```

Available tools:

- `gitbrain_config_show`
- `gitbrain_repo_show`
- `gitbrain_ingest_text`
- `gitbrain_ingest_file`
- `gitbrain_ingest_url`
- `gitbrain_ask`
- `gitbrain_edit`
- `gitbrain_index_status`
- `gitbrain_index_rebuild`

Most tools accept optional `workspace_root`, `repo`, and `kb` arguments. `workspace_root` tells the MCP server where to read `.gitbrain/config.json`; `repo` and `kb` override the configured knowledge repository for a single call.

For ingest tools, use `project` when the user says to put content into a project. For example, `project: "GitBrain project"` writes curated notes under `knowledge/areas/projects/gitbrain/`. Use `target_area` only for explicit advanced paths such as `projects/gitbrain`, and use `target_file` only when the exact curated Markdown file is known.

By default, `gitbrain_edit` previews planned edits. Set `apply` to `true` only when the agent should write Markdown changes.

## Commands

Show the configured knowledge repository:

```powershell
python -m gitbrain.cli config show
```

Show only the configured knowledge repository:

```powershell
python -m gitbrain.cli repo show
```

Use an existing local Git repository:

```powershell
python -m gitbrain.cli repo use C:\path\to\existing-knowledge-repo
```

Create a new local Git repository:

```powershell
python -m gitbrain.cli repo create C:\path\to\new-knowledge-repo
```

Any command can override the configured repository for one run:

```powershell
python -m gitbrain.cli --repo C:\path\to\another-repo --kb knowledge ask "What do we know?"
```

Ingest pasted text:

```powershell
python -m gitbrain.cli ingest --text "Your paragraph here" --title "Optional title"
```

Force the curated note into a specific area folder:

```powershell
python -m gitbrain.cli ingest --file "C:\path\to\notes.md" --title "Roadmap Notes" --target-area "projects/gitbrain"
```

Force the curated content into a specific file. If the file exists, GitBrain appends an update section; otherwise it creates the file:

```powershell
python -m gitbrain.cli ingest --file "C:\path\to\notes.md" --title "Roadmap Notes" --target-file "areas/projects/gitbrain-roadmap.md"
```

Use Azure OpenAI chat for organization but skip embeddings during indexing:

```powershell
python -m gitbrain.cli ingest --file "C:\path\to\notes.md" --title "Optional title" --no-embeddings
```

By default, ingest returns after Markdown files are written and committed, then continues chunk indexing and embeddings in a background job. To wait for indexing before returning:

```powershell
python -m gitbrain.cli ingest --file "C:\path\to\notes.md" --title "Optional title" --sync-index
```

Preview the planned update without writing source or curated files:

```powershell
python -m gitbrain.cli ingest --text "Your paragraph here" --title "Optional title" --review
```

Ingest a local Markdown or text file:

```powershell
python -m gitbrain.cli ingest --file notes.md --title "Design Notes"
```

Ingest a web page:

```powershell
python -m gitbrain.cli ingest --url https://example.com/article --title "Article title"
```

Ask a question:

```powershell
python -m gitbrain.cli ask "What decisions have we made about retrieval?"
```

Preview a natural-language edit plan without changing files:

```powershell
python -m gitbrain.cli edit "Remove the outdated synchronous embedding notes from the GitBrain architecture page"
```

Apply the natural-language edit after reviewing the plan:

```powershell
python -m gitbrain.cli edit "Rename the old GitBrain roadmap note to current roadmap" --apply
```

Natural-language edits can append a section, update a section, remove a section, remove a file, rename a file, or move a file. If the request is ambiguous, GitBrain prints the clarification reason and does not write files.

Inspect or repair the local retrieval index:

```powershell
python -m gitbrain.cli index status
python -m gitbrain.cli index rebuild
python -m gitbrain.cli index rebuild --no-embeddings
python -m gitbrain.cli index jobs
```

Use keyword chunk retrieval without embeddings:

```powershell
python -m gitbrain.cli ask "What decisions have we made about retrieval?" --no-embeddings
```

## How It Works

Each ingest stores the original input under `knowledge/sources/`; pasted text goes under `sources/pasted/`, local file ingests go under `sources/files/`, and web pages go under `sources/web/`. Web ingestion saves clean readable article text with the original URL in source metadata, not raw HTML, scripts, navigation, or boilerplate. GitBrain then updates the closest existing curated note, creates a new note under `knowledge/areas/`, or merges related existing notes into one better-titled consolidated note. It also rebuilds simple Markdown indexes. By default, GitBrain then returns after the Markdown changes are committed and continues local SQLite chunk indexing and embeddings in a background job. If the configured knowledge repository is a Git repository, GitBrain stages `knowledge/` and creates a local commit for each ingest.

GitBrain first retrieves likely candidate notes locally, then asks Azure OpenAI for a structured update plan. The plan can be `update_existing`, `create_new`, or `merge_existing`. The planned content is expected to reorganize the source into a clear Markdown hierarchy while preserving concrete details, constraints, commands, links, decisions, examples, and caveats. For `merge_existing`, GitBrain writes one consolidated note, removes superseded notes, clears their stale retrieval chunks, and reindexes the consolidated note. Users can override placement with `--target-area` or `--target-file`. Planned and user-specified paths are validated so writes stay under `knowledge/areas/`.

`edit` asks Azure OpenAI to convert a natural-language instruction into one safe operation: append a section, update a section, remove a section, remove a file, rename a file, or move a file. Preview is the default; `--apply` is required before Markdown is changed. All planned paths are validated under `knowledge/areas/`, Markdown indexes are rebuilt, changed files are reindexed, and a Git commit is created when possible.

The answer command first searches the local SQLite index for relevant Markdown chunks. If embeddings are available, retrieval uses a hybrid score combining semantic vector similarity and keyword similarity. If the local index is missing, it falls back to whole-note keyword retrieval. Azure OpenAI then synthesizes a concise answer using only retrieved evidence and returns citation paths. If it cannot find matching evidence, it says so instead of guessing.

If `sqlite-vec` is installed, semantic search uses a dedicated vector table. If it is not installed, GitBrain falls back to JSON-stored vectors and Python cosine similarity.
