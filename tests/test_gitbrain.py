from __future__ import annotations

import json
import os
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from gitbrain.config import AzureOpenAiConfig, config_with_azure, config_with_repo, load_config, redacted_config_dict, resolve_config, save_config
import gitbrain.cli as cli_module
import gitbrain.indexer as indexer_module
import gitbrain.ingest as ingest_module
import gitbrain.mcp_server as mcp_server
import gitbrain.service as service_module
from gitbrain.edit import apply_natural_language_edit
from gitbrain.indexer import connect, index_status, rebuild_index, search_chunks
from gitbrain.ingest import extract_article_text, ingest_text, strip_llm_content_wrapper
import gitbrain.llm as llm_module
from gitbrain.llm import AzureOpenAiEmbeddingProvider, AzureOpenAiProvider, EditPlan, KnowledgeExtraction, LlmAnswer, UpdatePlan, azure_cli_candidates, get_azure_ad_token, parse_powershell_token_output, prompt_excerpt
from gitbrain.qa import answer_question
from gitbrain.store import Note, ensure_git_repo


class FakeProvider:
    def extract(self, text: str, source_title: str | None = None) -> KnowledgeExtraction:
        return KnowledgeExtraction(
            title=source_title or "LLM Note",
            summary="LLM summary for durable knowledge.",
            topics=["knowledge management", "retrieval"],
            entities=["GitBrain"],
            decisions=["Use Markdown for curated notes."],
            action_items=["Add Azure OpenAI configuration."],
            suggested_area="technical-notes",
        )

    def plan_update(self, extraction: KnowledgeExtraction, text: str, candidates: list[Note], kb_root: Path) -> UpdatePlan:
        if candidates:
            rel = candidates[0].path.relative_to(kb_root).as_posix()
            return UpdatePlan("update_existing", rel, "Extends an existing note.", f"LLM planned update content. {text}")
        return UpdatePlan(
            "create_new",
            "areas/technical-notes/llm-note.md",
            "No candidate covers this topic.",
            f"LLM planned curated content. {text}",
        )

    def answer(self, question: str, evidence: list[Note], kb_root: Path) -> LlmAnswer:
        rel = evidence[0].path.relative_to(kb_root).as_posix()
        return LlmAnswer("LLM synthesized answer from evidence.", [rel])

    def plan_edit(self, instruction: str, candidates: list[Note], kb_root: Path) -> EditPlan:
        return EditPlan("needs_clarification", "", "Static fake provider needs an explicit edit plan.")


class StaticEditProvider(FakeProvider):
    def __init__(self, plan: EditPlan):
        self.plan = plan

    def plan_edit(self, instruction: str, candidates: list[Note], kb_root: Path) -> EditPlan:
        return self.plan


class MergeProvider(FakeProvider):
    def plan_update(self, extraction: KnowledgeExtraction, text: str, candidates: list[Note], kb_root: Path) -> UpdatePlan:
        paths = [note.path.relative_to(kb_root).as_posix() for note in candidates[:2]]
        return UpdatePlan(
            "merge_existing",
            paths[0] if paths else "areas/projects/merged.md",
            "Related notes should be consolidated.",
            "Merged curated content with the new incoming knowledge.",
            paths,
            "Unified Retrieval Notes",
        )


class FakeEmbeddingProvider:
    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if "automobile" in lower or "car" in lower or "vehicle" in lower else 0.0,
                    1.0 if "markdown" in lower else 0.0,
                    1.0 if "retrieval" in lower or "search" in lower else 0.0,
                ]
            )
        return vectors


class GitBrainTests(unittest.TestCase):
    def test_configured_repo_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp) / "workspace"
            repo = Path(temp) / "knowledge-repo"
            workspace.mkdir()
            repo.mkdir()

            save_config(workspace, config_with_repo(resolve_config(workspace), repo, "kb"))
            config = load_config(workspace)
            target = resolve_config(workspace, None, None)
            override = resolve_config(workspace, str(workspace), "other")

            self.assertIsNotNone(config)
            self.assertEqual(target.repo_root, repo.resolve())
            self.assertEqual(target.kb_dir, "kb")
            self.assertEqual(override.repo_root, workspace.resolve())
            self.assertEqual(override.kb_dir, "other")

    def test_config_stores_azure_openai_values_with_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            base = resolve_config(workspace)
            azure = AzureOpenAiConfig(
                auth_method="api_key",
                endpoint="https://example.openai.azure.com",
                api_key="secret",
                chat_deployment="chat",
                embedding_deployment="embed",
                api_version="2024-10-21",
                timeout_seconds=180,
            )
            save_config(workspace, config_with_azure(base, azure, "azure_openai", "azure_openai"))

            config = load_config(workspace)
            redacted = redacted_config_dict(config)

            self.assertEqual(config.azure_openai.chat_deployment, "chat")
            self.assertEqual(config.azure_openai.embedding_deployment, "embed")
            self.assertEqual(config.azure_openai.timeout_seconds, 180)
            self.assertEqual(redacted["azure_openai"]["api_key"], "***")

    def test_azure_ad_auth_does_not_require_api_key(self) -> None:
        config = AzureOpenAiConfig(
            auth_method="azure_ad",
            endpoint="https://example.openai.azure.com",
            api_key="",
            chat_deployment="chat",
        )

        provider = AzureOpenAiProvider.from_config(config)

        self.assertEqual(provider.auth_method, "azure_ad")

    def test_azure_ad_auth_uses_bearer_header(self) -> None:
        original = llm_module.get_azure_ad_token
        llm_module.get_azure_ad_token = lambda: "token"
        try:
            provider = AzureOpenAiProvider(
                endpoint="https://example.openai.azure.com",
                api_key="",
                deployment="chat",
                api_version="2024-10-21",
                auth_method="azure_ad",
            )

            headers = provider._headers()
        finally:
            llm_module.get_azure_ad_token = original

        self.assertEqual(headers["Authorization"], "Bearer token")
        self.assertNotIn("api-key", headers)

    def test_auth_test_skips_azure_ad_token_for_api_key_auth(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            save_config(
                workspace,
                config_with_azure(
                    resolve_config(workspace),
                    AzureOpenAiConfig(auth_method="api_key", endpoint="https://example.openai.azure.com", api_key="key"),
                    "",
                    "",
                ),
            )
            original_cwd = Path.cwd()
            original_token = cli_module.get_azure_ad_token
            original_chat = cli_module.load_llm_provider
            original_embeddings = cli_module.load_embedding_provider
            cli_module.get_azure_ad_token = lambda: (_ for _ in ()).throw(RuntimeError("should not request token"))
            cli_module.load_llm_provider = lambda workspace_root=None: None
            cli_module.load_embedding_provider = lambda workspace_root=None: None
            os.chdir(workspace)
            try:
                result = cli_module.handle_auth_test(object())
            finally:
                os.chdir(original_cwd)
                cli_module.get_azure_ad_token = original_token
                cli_module.load_llm_provider = original_chat
                cli_module.load_embedding_provider = original_embeddings

            self.assertEqual(result, 0)

    def test_embedding_provider_uses_configured_timeout(self) -> None:
        config = AzureOpenAiConfig(
            auth_method="api_key",
            endpoint="https://example.openai.azure.com",
            api_key="key",
            embedding_deployment="embed",
            timeout_seconds=180,
        )

        provider = AzureOpenAiEmbeddingProvider.from_config(config)

        self.assertEqual(provider.timeout_seconds, 180)

    def test_azure_ad_token_can_come_from_environment(self) -> None:
        original = os.environ.get("AZURE_OPENAI_ACCESS_TOKEN")
        os.environ["AZURE_OPENAI_ACCESS_TOKEN"] = "env-token"
        try:
            token = get_azure_ad_token()
        finally:
            if original is None:
                os.environ.pop("AZURE_OPENAI_ACCESS_TOKEN", None)
            else:
                os.environ["AZURE_OPENAI_ACCESS_TOKEN"] = original

        self.assertEqual(token, "env-token")

    def test_powershell_token_parser_ignores_warnings(self) -> None:
        output = """
WARNING: Upcoming breaking changes in the cmdlet 'Get-AzAccessToken' :
The Token property of the output type will be changed from String to SecureString.
GITBRAIN_TOKEN:ey.test.token
"""

        token = parse_powershell_token_output(output)

        self.assertEqual(token, "ey.test.token")

    def test_azure_cli_candidates_include_windows_launcher_names(self) -> None:
        candidates = azure_cli_candidates()

        self.assertIn("az", candidates)
        self.assertIn("az.cmd", candidates)

    def test_chat_request_network_error_has_context(self) -> None:
        provider = AzureOpenAiProvider(
            endpoint="https://example.openai.azure.com",
            api_key="key",
            deployment="chat",
            api_version="2024-10-21",
        )
        original = llm_module.urllib.request.urlopen
        llm_module.urllib.request.urlopen = lambda request, timeout=60: (_ for _ in ()).throw(urllib.error.URLError("blocked"))
        try:
            with self.assertRaises(RuntimeError) as error:
                provider._chat_json("system", "user")
        finally:
            llm_module.urllib.request.urlopen = original

        self.assertIn("Endpoint: https://example.openai.azure.com", str(error.exception))
        self.assertIn("deployment: chat", str(error.exception))

    def test_prompt_excerpt_keeps_head_and_tail(self) -> None:
        text = "a" * 50 + "middle" + "z" * 50

        excerpt = prompt_excerpt(text, 40)

        self.assertIn("omitted", excerpt)
        self.assertTrue(excerpt.startswith("a" * 20))
        self.assertTrue(excerpt.endswith("z" * 20))

    def test_plan_update_prompt_requires_detail_preserving_reorganization(self) -> None:
        provider = AzureOpenAiProvider(
            endpoint="https://example.openai.azure.com",
            api_key="key",
            deployment="chat",
            api_version="2024-10-21",
        )
        captured = {}

        def fake_chat(system: str, user: str) -> dict[str, object]:
            captured["system"] = system
            captured["user"] = user
            return {
                "action": "create_new",
                "target_path": "areas/projects/detail-preserving.md",
                "reason": "Test plan.",
                "content": "## Details\n\nPreserved details.",
                "merge_paths": [],
                "title": "Detail Preserving",
            }

        provider._chat_json = fake_chat
        extraction = KnowledgeExtraction(title="Detail Preserving", summary="Brief metadata.", suggested_area="projects")

        provider.plan_update(extraction, "Fact A. Constraint B. Command C.", [], Path("knowledge"))

        self.assertIn("reorganize", captured["system"])
        self.assertIn("Do not summarize away details", captured["user"])
        self.assertIn("Preserve specific facts", captured["user"])
        self.assertIn("do not omit source details", captured["user"])
        self.assertIn("must not start with a top-level # title", captured["user"])

    def test_strip_llm_content_wrapper_removes_duplicate_title_and_frontmatter(self) -> None:
        content = """
---
title: "LLM Inference Benchmarking Cost"
---

# LLM Inference Benchmarking Cost

---

## Organized Knowledge

## Overview

Preserved benchmark details.
"""

        stripped = strip_llm_content_wrapper(content, "LLM Inference Benchmarking Cost")

        self.assertTrue(stripped.startswith("## Overview"))
        self.assertIn("Preserved benchmark details.", stripped)
        self.assertNotIn("title:", stripped)
        self.assertNotIn("# LLM Inference Benchmarking Cost", stripped)
        self.assertNotIn("Organized Knowledge", stripped)

    def test_ensure_git_repo_initializes_repository(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp) / "new-knowledge-repo"

            created = ensure_git_repo(repo)
            created_again = ensure_git_repo(repo)

            self.assertTrue(created)
            self.assertFalse(created_again)
            self.assertTrue((repo / ".git").exists())

    def test_top_level_init_command_is_removed(self) -> None:
        parser = cli_module.build_parser()

        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["init"])

    def test_repo_create_creates_kb_hierarchy_and_configures_repo(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp) / "workspace"
            repo = Path(temp) / "knowledge-repo"
            workspace.mkdir()
            original_cwd = Path.cwd()
            os.chdir(workspace)
            try:
                with redirect_stdout(StringIO()):
                    result = cli_module.handle_repo_create(type("Args", (), {"path": str(repo), "kb": "knowledge", "remote": None})())
                config = load_config(workspace)
            finally:
                os.chdir(original_cwd)

            self.assertEqual(result, 0)
            self.assertTrue((repo / ".git").exists())
            self.assertTrue((repo / "knowledge" / "areas" / "projects").exists())
            self.assertTrue((repo / "knowledge" / "sources" / "files").exists())
            self.assertFalse((repo / "knowledge" / "inbox").exists())
            self.assertEqual(config.repo_root, repo.resolve())

    def test_repo_use_creates_kb_hierarchy_and_configures_existing_repo(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp) / "workspace"
            repo = Path(temp) / "existing-repo"
            workspace.mkdir()
            ensure_git_repo(repo)
            original_cwd = Path.cwd()
            os.chdir(workspace)
            try:
                with redirect_stdout(StringIO()):
                    result = cli_module.handle_repo_use(type("Args", (), {"path": str(repo), "kb": "knowledge"})())
                config = load_config(workspace)
            finally:
                os.chdir(original_cwd)

            self.assertEqual(result, 0)
            self.assertTrue((repo / "knowledge" / "areas" / "projects").exists())
            self.assertTrue((repo / "knowledge" / "sources" / "files").exists())
            self.assertFalse((repo / "knowledge" / "inbox").exists())
            self.assertEqual(config.repo_root, repo.resolve())

    def test_read_input_file_defaults_to_files_source_type(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "notes.md"
            path.write_text("File source content.", encoding="utf-8")
            args = type("Args", (), {"text": None, "file": str(path), "url": None, "source_type": None})()

            text, source_url, source_type = cli_module.read_input(args)

            self.assertEqual(text, "File source content.")
            self.assertIsNone(source_url)
            self.assertEqual(source_type, "files")

    def test_ingest_file_tool_defaults_to_files_source_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            file_path = root / "source-note.md"
            file_path.write_text("File tool content should preserve original file source.", encoding="utf-8")

            original = service_module.require_llm_provider
            service_module.require_llm_provider = lambda workspace_root=None, purpose="GitBrain": FakeProvider()
            try:
                result = service_module.ingest_file_tool(
                    path=str(file_path),
                    title="File Tool Source",
                    workspace_root=root,
                    no_commit=True,
                    no_embeddings=True,
                    sync_index=True,
                )
            finally:
                service_module.require_llm_provider = original

            self.assertIn("sources\\files", result["source_path"])

    def test_ingest_file_tool_project_places_note_under_project_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            file_path = root / "architecture.md"
            file_path.write_text("GitBrain architecture content for project placement.", encoding="utf-8")

            original = service_module.require_llm_provider
            service_module.require_llm_provider = lambda workspace_root=None, purpose="GitBrain": FakeProvider()
            try:
                result = service_module.ingest_file_tool(
                    path=str(file_path),
                    title="Architecture",
                    project="GitBrain project",
                    workspace_root=root,
                    no_commit=True,
                    no_embeddings=True,
                    sync_index=True,
                )
            finally:
                service_module.require_llm_provider = original

            self.assertIn("areas\\projects\\gitbrain", result["curated_path"])
            self.assertEqual(result["target_area"], "projects/gitbrain")

    def test_ingest_file_tool_rejects_project_with_target_area(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            file_path = root / "architecture.md"
            file_path.write_text("Ambiguous placement.", encoding="utf-8")

            original = service_module.require_llm_provider
            service_module.require_llm_provider = lambda workspace_root=None, purpose="GitBrain": FakeProvider()
            try:
                with self.assertRaises(ValueError):
                    service_module.ingest_file_tool(
                        path=str(file_path),
                        project="GitBrain",
                        target_area="general",
                        workspace_root=root,
                        no_commit=True,
                        no_embeddings=True,
                    )
            finally:
                service_module.require_llm_provider = original

    def test_extract_article_text_removes_html_boilerplate(self) -> None:
        html = """
        <html>
          <head><title>Ignored</title><style>.hidden{display:none}</style><script>alert('x')</script></head>
          <body>
            <header>Site navigation should disappear</header>
            <nav>Home Docs Contact</nav>
            <main>
              <article>
                <h1>Readable Architecture Notes</h1>
                <p>GitBrain keeps durable knowledge in curated Markdown files with source citations.</p>
                <p>It indexes changed notes so later answers can use grounded retrieval evidence.</p>
              </article>
            </main>
            <aside class="sidebar related">Related links should disappear</aside>
            <footer>Copyright should disappear</footer>
          </body>
        </html>
        """

        text = extract_article_text(html)

        self.assertIn("Readable Architecture Notes", text)
        self.assertIn("durable knowledge", text)
        self.assertIn("grounded retrieval evidence", text)
        self.assertNotIn("alert", text)
        self.assertNotIn("Site navigation", text)
        self.assertNotIn("Related links", text)
        self.assertNotIn("Copyright", text)

    def test_extract_article_text_removes_blog_chrome_lines(self) -> None:
        html = """
        <html><body><article>
        <p>Agentic AI / Generative AI</p>
        <p>English中文</p>
        <h1>LLM Inference Benchmarking</h1>
        <p>Like</p>
        <p>Discuss (0)</p>
        <p>AI-Generated Summary</p>
        <p>This autogenerated summary should disappear.</p>
        <p>AI-generated content may summarize information incompletely. Verify important information.</p>
        <p>The real article explains how benchmarking data supports TCO calculations.</p>
        </article></body></html>
        """

        text = extract_article_text(html)

        self.assertIn("LLM Inference Benchmarking", text)
        self.assertIn("benchmarking data supports TCO calculations", text)
        self.assertNotIn("Agentic AI", text)
        self.assertNotIn("English", text)
        self.assertNotIn("Like", text)
        self.assertNotIn("Discuss", text)
        self.assertNotIn("autogenerated summary", text)

    def test_ingest_url_tool_stores_clean_source_with_original_url(self) -> None:
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

            def read(self) -> bytes:
                return b"""
                <html><body>
                  <nav>Navigation noise</nav>
                  <article>
                    <h1>GitBrain Web Ingest</h1>
                    <p>Clean article text should be preserved as the original source body.</p>
                  </article>
                  <script>console.log('noise')</script>
                </body></html>
                """

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original_provider = service_module.require_llm_provider
            original_urlopen = ingest_module.urllib.request.urlopen
            service_module.require_llm_provider = lambda workspace_root=None, purpose="GitBrain": FakeProvider()
            ingest_module.urllib.request.urlopen = lambda request, timeout=20: FakeResponse()
            try:
                result = service_module.ingest_url_tool(
                    url="https://example.com/gitbrain-web-ingest",
                    title="GitBrain Web Ingest",
                    workspace_root=root,
                    no_commit=True,
                    no_embeddings=True,
                    sync_index=True,
                )
            finally:
                service_module.require_llm_provider = original_provider
                ingest_module.urllib.request.urlopen = original_urlopen

            source = Path(result["source_path"]).read_text(encoding="utf-8")
            self.assertIn('source_url: "https://example.com/gitbrain-web-ingest"', source)
            self.assertIn("Clean article text should be preserved", source)
            self.assertNotIn("Navigation noise", source)
            self.assertNotIn("console.log", source)

    def test_ingest_creates_source_curated_note_and_indexes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            text = "GitBrain should store pasted knowledge in Markdown. The project roadmap needs reliable citations."
            result = ingest_text(root, text, source_title="GitBrain Roadmap", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False)

            self.assertEqual(result.action, "created")
            self.assertTrue(result.source_path.exists())
            self.assertTrue(result.curated_path.exists())
            self.assertGreater(result.indexed_chunks, 0)
            self.assertTrue((root / "knowledge" / "indexes" / "topic-index.md").exists())
            status = index_status(root, "knowledge")
            self.assertGreater(status["chunks"], 0)
            self.assertIn("sqlite_vec", status)
            self.assertIn("vector_index_chunks", status)

    def test_ingest_requires_llm_provider(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = service_module.require_llm_provider
            service_module.require_llm_provider = lambda workspace_root=None, purpose="GitBrain": (_ for _ in ()).throw(RuntimeError(f"{purpose} requires an LLM provider."))
            try:
                with self.assertRaises(RuntimeError) as error:
                    service_module.ingest_text_tool("This should require an LLM.", title="No LLM", workspace_root=root, no_commit=True)
            finally:
                service_module.require_llm_provider = original

            self.assertIn("requires an LLM provider", str(error.exception))

    def test_ingest_updates_similar_existing_note(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = "The retrieval design uses Markdown citations and keyword search for knowledge answers."
            second = "Knowledge answers should include citations from Markdown files and use retrieval search."

            ingest_text(root, first, source_title="Retrieval Design", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False)
            result = ingest_text(root, second, source_title="Retrieval Follow Up", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False)

            self.assertEqual(result.action, "updated")
            self.assertGreater(result.indexed_chunks, 0)
            self.assertIn("Update: Retrieval Follow Up", result.curated_path.read_text(encoding="utf-8"))

    def test_ingest_can_target_area(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = ingest_text(
                root,
                "Target area should place this note under a user selected folder.",
                source_title="Target Area",
                commit=False,
                llm_provider=FakeProvider(),
                use_embeddings=False,
                async_index=False,
                target_area="projects/gitbrain",
            )

            content = result.curated_path.read_text(encoding="utf-8")

            self.assertIn("areas\\projects\\gitbrain", str(result.curated_path))
            self.assertIn("](../../../sources/pasted/", content)
            self.assertEqual(result.action, "created")
            self.assertEqual(result.plan_reason, "User-specified target area.")

    def test_ingest_can_target_file_for_create_and_update(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = ingest_text(
                root,
                "The first targeted update creates a specific file.",
                source_title="Target File",
                commit=False,
                llm_provider=FakeProvider(),
                use_embeddings=False,
                async_index=False,
                target_file="areas/projects/gitbrain-roadmap.md",
            )
            second = ingest_text(
                root,
                "The second targeted update appends to the same specific file.",
                source_title="Target File Follow Up",
                commit=False,
                llm_provider=FakeProvider(),
                use_embeddings=False,
                async_index=False,
                target_file="areas/projects/gitbrain-roadmap.md",
            )

            self.assertEqual(first.action, "created")
            self.assertEqual(second.action, "updated")
            self.assertEqual(first.curated_path, second.curated_path)
            self.assertIn("Update: Target File Follow Up", second.curated_path.read_text(encoding="utf-8"))

    def test_ingest_rejects_unsafe_target_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            with self.assertRaises(ValueError):
                ingest_text(
                    root,
                    "Unsafe target should be rejected.",
                    source_title="Unsafe",
                    commit=False,
                    llm_provider=FakeProvider(),
                    target_file="../outside.md",
                )

    def test_ingest_can_merge_related_existing_notes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = ingest_text(
                root,
                "Retrieval note alpha covers Markdown citations and local search.",
                source_title="Retrieval Alpha",
                commit=False,
                llm_provider=FakeProvider(),
                use_embeddings=False,
                async_index=False,
                target_file="areas/projects/retrieval-alpha.md",
            )
            second = ingest_text(
                root,
                "Retrieval note beta covers Markdown citations and semantic search.",
                source_title="Retrieval Beta",
                commit=False,
                llm_provider=FakeProvider(),
                use_embeddings=False,
                async_index=False,
                target_file="areas/projects/retrieval-beta.md",
            )

            result = ingest_text(
                root,
                "A new retrieval update ties the alpha and beta notes together.",
                source_title="Retrieval Merge",
                commit=False,
                llm_provider=MergeProvider(),
                use_embeddings=False,
                async_index=False,
            )
            content = result.curated_path.read_text(encoding="utf-8")

            self.assertEqual(result.action, "merged")
            self.assertIn(result.curated_path, {first.curated_path, second.curated_path})
            self.assertTrue(result.curated_path.exists())
            old_paths = {first.curated_path, second.curated_path} - {result.curated_path}
            self.assertTrue(all(not path.exists() for path in old_paths))
            self.assertIn("# Unified Retrieval Notes", content)
            self.assertIn("Merged curated content", content)
            self.assertIn("areas/projects/retrieval-beta.md", content)
            self.assertGreater(result.indexed_chunks, 0)

    def test_ingest_survives_indexing_failure_after_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = ingest_module.index_curated_file

            def fail_index(*args, **kwargs):
                raise RuntimeError("embedding failed")

            ingest_module.index_curated_file = fail_index
            try:
                result = ingest_text(
                    root,
                    "Knowledge should still be written when indexing fails.",
                    source_title="Index Failure",
                    commit=False,
                    llm_provider=FakeProvider(),
                    use_embeddings=True,
                    async_index=False,
                )
            finally:
                ingest_module.index_curated_file = original

            self.assertTrue(result.curated_path.exists())
            self.assertEqual(result.indexed_chunks, 0)
            self.assertIn("embedding failed", result.index_error)

    def test_answer_question_returns_citation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ingest_text(
                root,
                "The first GitBrain MVP supports pasted text ingestion and question answering with citations.",
                source_title="MVP Scope",
                commit=False,
                llm_provider=FakeProvider(),
                use_embeddings=False,
                async_index=False,
            )

            answer = answer_question(root, "Does the MVP support pasted text?", llm_provider=FakeProvider(), use_embeddings=False)

            self.assertEqual(answer.text, "LLM synthesized answer from evidence.")
            self.assertTrue(answer.citations)
            self.assertNotIn("created_at", answer.text)

    def test_answer_question_requires_llm_provider(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = service_module.require_llm_provider
            service_module.require_llm_provider = lambda workspace_root=None, purpose="GitBrain": (_ for _ in ()).throw(RuntimeError(f"{purpose} requires an LLM provider."))
            try:
                with self.assertRaises(RuntimeError) as error:
                    service_module.ask_tool("What do we know?", workspace_root=root)
            finally:
                service_module.require_llm_provider = original

            self.assertIn("Q&A requires an LLM provider", str(error.exception))

    def test_rebuild_index_and_chunk_search(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ingest_text(root, "Chunk indexing stores Markdown sections for retrieval.", source_title="Chunk Index", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False)

            count = rebuild_index(root, use_embeddings=False)
            hits = search_chunks(root, "What stores Markdown sections?", kb_dir="knowledge", use_embeddings=False)

            self.assertGreater(count, 0)
            self.assertTrue(hits)
            self.assertIn("Markdown sections", hits[0].chunk.text)

    def test_rebuild_index_clears_stale_vector_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ingest_text(root, "Vector rebuild cleanup note.", source_title="Vector Cleanup", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False)
            connection = connect(root, "knowledge")
            try:
                connection.execute("CREATE TABLE IF NOT EXISTS chunk_vectors (embedding BLOB)")
                connection.execute("CREATE TABLE IF NOT EXISTS chunk_vector_map (rowid INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE NOT NULL)")
                cursor = connection.execute("INSERT INTO chunk_vectors (embedding) VALUES (?)", (b"stale",))
                connection.execute("INSERT INTO chunk_vector_map (rowid, chunk_id) VALUES (?, ?)", (cursor.lastrowid, "stale#0000"))
                connection.commit()
            finally:
                connection.close()
            original = indexer_module.sqlite_vec_available
            indexer_module.sqlite_vec_available = lambda: True
            try:
                rebuild_index(root, use_embeddings=False)
            finally:
                indexer_module.sqlite_vec_available = original
            connection = connect(root, "knowledge")
            try:
                vector_rows = connection.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0]
                map_rows = connection.execute("SELECT COUNT(*) FROM chunk_vector_map").fetchone()[0]
            finally:
                connection.close()

            self.assertEqual(vector_rows, 0)
            self.assertEqual(map_rows, 0)

    def test_embedding_index_supports_semantic_chunk_search(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = ingest_text(root, "An automobile maintenance note tracks vehicle service history.", source_title="Vehicle Service", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False)

            count = rebuild_index(root, embedding_provider=FakeEmbeddingProvider())
            status = index_status(root, "knowledge")
            hits = search_chunks(root, "car service records", kb_dir="knowledge", embedding_provider=FakeEmbeddingProvider())

            self.assertGreater(result.indexed_chunks, 0)
            self.assertGreater(count, 0)
            self.assertGreater(status["embedded_chunks"], 0)
            self.assertTrue(hits)
            self.assertGreater(hits[0].vector_score, 0)

    def test_llm_provider_creates_curated_note(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = ingest_text(
                root,
                "Azure OpenAI should extract structured knowledge for GitBrain.",
                source_title="LLM Integration",
                commit=False,
                llm_provider=FakeProvider(),
                use_embeddings=False,
                async_index=False,
            )

            self.assertEqual(result.action, "created")
            self.assertEqual(result.plan_reason, "No candidate covers this topic.")
            content = result.curated_path.read_text(encoding="utf-8")
            self.assertIn("LLM planned curated content", content)
            self.assertIn("Use Markdown for curated notes", content)

    def test_review_mode_does_not_write_source_or_curated_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = ingest_text(
                root,
                "Review mode should preview LLM changes before writing.",
                source_title="Review Mode",
                commit=False,
                review=True,
                llm_provider=FakeProvider(),
            )

            self.assertTrue(result.reviewed)
            self.assertIn("Review mode", result.action)
            self.assertFalse(result.source_path.exists())
            self.assertFalse(result.curated_path.exists())

    def test_llm_answer_synthesis_uses_provider(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ingest_text(root, "GitBrain asks questions with cited evidence.", source_title="QA", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False)

            answer = answer_question(root, "How does GitBrain ask questions with cited evidence?", llm_provider=FakeProvider(), use_embeddings=False)

            self.assertEqual(answer.text, "LLM synthesized answer from evidence.")
            self.assertTrue(answer.citations)

    def test_natural_language_edit_preview_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            note = ingest_text(root, "Preview edit keeps original content.", source_title="Preview Edit", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False, target_file="areas/projects/edit-preview.md")
            original = note.curated_path.read_text(encoding="utf-8")
            provider = StaticEditProvider(EditPlan("append_section", "areas/projects/edit-preview.md", "Add a detail.", "Details", "New preview detail."))

            result = apply_natural_language_edit(root, "knowledge", "append detail", provider=provider, apply=False, use_embeddings=False, async_index=False)

            self.assertFalse(result.applied)
            self.assertEqual(note.curated_path.read_text(encoding="utf-8"), original)

    def test_natural_language_edit_append_section(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            note = ingest_text(root, "Append edit starts here.", source_title="Append Edit", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False, target_file="areas/projects/edit-append.md")
            provider = StaticEditProvider(EditPlan("append_section", "areas/projects/edit-append.md", "Add detail.", "Details", "Appended knowledge."))

            result = apply_natural_language_edit(root, "knowledge", "append detail", provider=provider, apply=True, commit=False, use_embeddings=False, async_index=False)

            self.assertTrue(result.applied)
            self.assertGreater(result.indexed_chunks, 0)
            content = note.curated_path.read_text(encoding="utf-8")
            self.assertIn("## Details", content)
            self.assertIn("Appended knowledge.", content)

    def test_natural_language_edit_update_section(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            note = ingest_text(root, "Update edit starts here.", source_title="Update Edit", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False, target_file="areas/projects/edit-update.md")
            provider = StaticEditProvider(EditPlan("update_section", "areas/projects/edit-update.md", "Refresh topics.", "Topics", "Replacement topics."))

            result = apply_natural_language_edit(root, "knowledge", "update topics", provider=provider, apply=True, commit=False, use_embeddings=False, async_index=False)
            content = note.curated_path.read_text(encoding="utf-8")

            self.assertTrue(result.applied)
            self.assertIn("Replacement topics.", content)
            self.assertNotIn("- knowledge management", content)

    def test_natural_language_edit_remove_section(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            note = ingest_text(root, "Remove edit starts here.", source_title="Remove Edit", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False, target_file="areas/projects/edit-remove-section.md")
            provider = StaticEditProvider(EditPlan("remove_section", "areas/projects/edit-remove-section.md", "Remove topics.", "Topics"))

            result = apply_natural_language_edit(root, "knowledge", "remove topics", provider=provider, apply=True, commit=False, use_embeddings=False, async_index=False)
            content = note.curated_path.read_text(encoding="utf-8")

            self.assertTrue(result.applied)
            self.assertNotIn("## Topics", content)

    def test_natural_language_edit_rename_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            note = ingest_text(root, "Rename edit starts here.", source_title="Rename Edit", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False, target_file="areas/projects/edit-rename-old.md")
            new_path = root / "knowledge" / "areas" / "projects" / "edit-rename-new.md"
            provider = StaticEditProvider(EditPlan("rename_file", "areas/projects/edit-rename-old.md", "Rename file.", new_path="areas/projects/edit-rename-new.md"))

            result = apply_natural_language_edit(root, "knowledge", "rename file", provider=provider, apply=True, commit=False, use_embeddings=False, async_index=False)

            self.assertTrue(result.applied)
            self.assertFalse(note.curated_path.exists())
            self.assertTrue(new_path.exists())
            self.assertGreater(result.indexed_chunks, 0)

    def test_natural_language_edit_move_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            note = ingest_text(root, "Move edit starts here.", source_title="Move Edit", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False, target_file="areas/projects/edit-move-old.md")
            new_path = root / "knowledge" / "areas" / "technical-notes" / "edit-move-new.md"
            provider = StaticEditProvider(EditPlan("move_file", "areas/projects/edit-move-old.md", "Move file.", new_path="areas/technical-notes/edit-move-new.md"))

            result = apply_natural_language_edit(root, "knowledge", "move file", provider=provider, apply=True, commit=False, use_embeddings=False, async_index=False)

            self.assertTrue(result.applied)
            self.assertFalse(note.curated_path.exists())
            self.assertTrue(new_path.exists())

    def test_natural_language_edit_remove_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            note = ingest_text(root, "Remove file edit starts here.", source_title="Remove File Edit", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False, target_file="areas/projects/edit-remove-file.md")
            provider = StaticEditProvider(EditPlan("remove_file", "areas/projects/edit-remove-file.md", "Remove outdated file."))

            result = apply_natural_language_edit(root, "knowledge", "remove file", provider=provider, apply=True, commit=False, use_embeddings=False, async_index=False)

            self.assertTrue(result.applied)
            self.assertFalse(note.curated_path.exists())

    def test_natural_language_edit_rejects_unsafe_llm_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ingest_text(root, "Unsafe edit starts here.", source_title="Unsafe Edit", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False, target_file="areas/projects/edit-unsafe.md")
            provider = StaticEditProvider(EditPlan("remove_file", "../outside.md", "Unsafe path."))

            with self.assertRaises(ValueError):
                apply_natural_language_edit(root, "knowledge", "unsafe", provider=provider, apply=True, commit=False)

    def test_natural_language_edit_clarification_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            note = ingest_text(root, "Clarification edit starts here.", source_title="Clarify Edit", commit=False, llm_provider=FakeProvider(), use_embeddings=False, async_index=False, target_file="areas/projects/edit-clarify.md")
            original = note.curated_path.read_text(encoding="utf-8")
            provider = StaticEditProvider(EditPlan("needs_clarification", "", "Which file should be changed?"))

            result = apply_natural_language_edit(root, "knowledge", "change it", provider=provider, apply=True, commit=False)

            self.assertFalse(result.applied)
            self.assertEqual(note.curated_path.read_text(encoding="utf-8"), original)

    def test_mcp_initialize_and_list_tools(self) -> None:
        init = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        listed = mcp_server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})

        self.assertEqual(init["result"]["serverInfo"]["name"], "gitbrain")
        names = {tool["name"] for tool in listed["result"]["tools"]}
        tools = {tool["name"]: tool for tool in listed["result"]["tools"]}
        self.assertIn("gitbrain_ingest_text", names)
        self.assertIn("gitbrain_ask", names)
        self.assertIn("gitbrain_edit", names)
        self.assertEqual(tools["gitbrain_ingest_text"]["inputSchema"]["properties"]["source_type"]["default"], "pasted")
        self.assertEqual(tools["gitbrain_ingest_file"]["inputSchema"]["properties"]["source_type"]["default"], "files")
        self.assertIn("project", tools["gitbrain_ingest_file"]["inputSchema"]["properties"])

    def test_mcp_repo_show_tool(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            response = mcp_server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "gitbrain_repo_show",
                        "arguments": {"workspace_root": temp},
                    },
                }
            )

            payload = json.loads(response["result"]["content"][0]["text"])
            self.assertEqual(payload["kb_dir"], "knowledge")
            self.assertEqual(payload["repo_root"], str(Path(temp).resolve()))

    def test_async_index_returns_job_log_without_waiting(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = ingest_module.launch_index_job
            ingest_module.launch_index_job = lambda *args, **kwargs: root / "job.log"
            try:
                result = ingest_text(
                    root,
                    "Async indexing should start a background job after writing Markdown.",
                    source_title="Async Index",
                    commit=False,
                    llm_provider=FakeProvider(),
                    use_embeddings=False,
                    async_index=True,
                )
            finally:
                ingest_module.launch_index_job = original

            self.assertTrue(result.curated_path.exists())
            self.assertEqual(result.indexed_chunks, 0)
            self.assertTrue(result.index_job_log)


if __name__ == "__main__":
    unittest.main()
