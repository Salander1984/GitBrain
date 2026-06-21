# GitBrain Commands

Show the full local configuration with secrets redacted:

```powershell
python -m gitbrain.cli config show
```

Show the configured knowledge repository:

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

Override the configured repository for one command:

```powershell
python -m gitbrain.cli --repo C:\path\to\another-repo --kb knowledge ask "What do we know?"
```

Ingest pasted text:

```powershell
python -m gitbrain.cli ingest --text "Your paragraph here" --title "Optional title"
```

Ingest a local Markdown or text file:

```powershell
python -m gitbrain.cli ingest --file notes.md --title "Design Notes"
```

Ingest a web page:

```powershell
python -m gitbrain.cli ingest --url https://example.com/article --title "Article title"
```

Force the curated note into a specific area folder:

```powershell
python -m gitbrain.cli ingest --file "C:\path\to\notes.md" --title "Roadmap Notes" --target-area "projects/gitbrain"
```

Force the curated content into a specific file:

```powershell
python -m gitbrain.cli ingest --file "C:\path\to\notes.md" --title "Roadmap Notes" --target-file "areas/projects/gitbrain-roadmap.md"
```

Skip embeddings during indexing:

```powershell
python -m gitbrain.cli ingest --file "C:\path\to\notes.md" --title "Optional title" --no-embeddings
```

Wait for indexing before returning:

```powershell
python -m gitbrain.cli ingest --file "C:\path\to\notes.md" --title "Optional title" --sync-index
```

Preview ingest without writing files:

```powershell
python -m gitbrain.cli ingest --text "Your paragraph here" --title "Optional title" --review
```

Ask a question:

```powershell
python -m gitbrain.cli ask "What decisions have we made about retrieval?"
```

Use keyword retrieval without embeddings:

```powershell
python -m gitbrain.cli ask "What decisions have we made about retrieval?" --no-embeddings
```

Preview a natural-language edit:

```powershell
python -m gitbrain.cli edit "Remove the outdated synchronous embedding notes from the GitBrain architecture page"
```

Apply a natural-language edit:

```powershell
python -m gitbrain.cli edit "Rename the old GitBrain roadmap note to current roadmap" --apply
```

Inspect or repair the local retrieval index:

```powershell
python -m gitbrain.cli index status
python -m gitbrain.cli index rebuild
python -m gitbrain.cli index rebuild --no-embeddings
python -m gitbrain.cli index jobs
```
