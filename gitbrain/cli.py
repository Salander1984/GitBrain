from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import AzureOpenAiConfig, azure_with_env, config_with_azure, config_with_repo, default_config, load_config, redacted_config_dict, resolve_config, save_config
from .edit import apply_natural_language_edit, format_edit_preview
from .indexer import index_curated_file, index_status, latest_job_log, rebuild_index
from .ingest import fetch_url, ingest_text
from .llm import get_azure_ad_token, load_embedding_provider, load_llm_provider, require_llm_provider
from .qa import answer_question
from .store import ensure_git_repo, ensure_repo, get_git_remote, set_git_remote


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gitbrain", description="Git-backed knowledge management assistant")
    parser.add_argument("--repo", help="Knowledge repository root. Overrides configured default.")
    parser.add_argument("--kb", help="Knowledge base directory. Overrides configured default.")
    sub = parser.add_subparsers(dest="command", required=True)

    config = sub.add_parser("config", help="Manage GitBrain local configuration")
    config_sub = config.add_subparsers(dest="config_command", required=True)
    config_init = config_sub.add_parser("init", help="Create a local config file with defaults")
    config_init.set_defaults(handler=handle_config_init)
    config_show = config_sub.add_parser("show", help="Show local config with secrets redacted")
    config_show.set_defaults(handler=handle_config_show)
    config_azure = config_sub.add_parser("set-azure", help="Store Azure OpenAI settings in local config")
    config_azure.add_argument("--endpoint", required=True)
    config_azure.add_argument("--api-key", default="")
    config_azure.add_argument("--auth-method", default="api_key", choices=["api_key", "azure_ad"])
    config_azure.add_argument("--chat-deployment", default="")
    config_azure.add_argument("--embedding-deployment", default="")
    config_azure.add_argument("--api-version", default="2024-10-21")
    config_azure.set_defaults(handler=handle_config_set_azure)

    auth = sub.add_parser("auth", help="Test Azure OpenAI authentication and deployments")
    auth_sub = auth.add_subparsers(dest="auth_command", required=True)
    auth_test = auth_sub.add_parser("test", help="Test Azure token, chat deployment, and embedding deployment")
    auth_test.set_defaults(handler=handle_auth_test)

    repo = sub.add_parser("repo", help="Configure the knowledge Git repository")
    repo_sub = repo.add_subparsers(dest="repo_command", required=True)
    use = repo_sub.add_parser("use", help="Use an existing local Git repository for knowledge storage")
    use.add_argument("path", help="Path to an existing local repository")
    use.add_argument("--kb", default="knowledge", help="Knowledge base directory inside the repository")
    use.set_defaults(handler=handle_repo_use)
    create = repo_sub.add_parser("create", help="Create a new local Git repository for knowledge storage")
    create.add_argument("path", help="Path for the new or empty local repository")
    create.add_argument("--kb", default="knowledge", help="Knowledge base directory inside the repository")
    create.add_argument("--remote", help="Optional remote URL to set as origin")
    create.set_defaults(handler=handle_repo_create)
    show = repo_sub.add_parser("show", help="Show the configured knowledge repository")
    show.set_defaults(handler=handle_repo_show)

    index = sub.add_parser("index", help="Manage the local retrieval index")
    index_sub = index.add_subparsers(dest="index_command", required=True)
    rebuild = index_sub.add_parser("rebuild", help="Rebuild the local chunk index from curated notes")
    rebuild.add_argument("--no-embeddings", action="store_true", help="Rebuild keyword chunks without Azure OpenAI embeddings")
    rebuild.set_defaults(handler=handle_index_rebuild)
    status = index_sub.add_parser("status", help="Show local chunk index status")
    status.set_defaults(handler=handle_index_status)
    file_index = index_sub.add_parser("file", help="Index one curated Markdown file")
    file_index.add_argument("path", help="Curated note path relative to the knowledge base, or an absolute path")
    file_index.add_argument("--no-embeddings", action="store_true", help="Index keyword chunks without Azure OpenAI embeddings")
    file_index.add_argument("--log", help="Optional log path for background worker output")
    file_index.set_defaults(handler=handle_index_file)
    jobs = index_sub.add_parser("jobs", help="Show the latest background indexing job log")
    jobs.set_defaults(handler=handle_index_jobs)

    ingest = sub.add_parser("ingest", help="Ingest pasted text, a file, or a URL")
    ingest.add_argument("--text", help="Text to ingest")
    ingest.add_argument("--file", help="UTF-8 text/Markdown file to ingest")
    ingest.add_argument("--url", help="Web page URL to fetch and ingest")
    ingest.add_argument("--source-type", choices=["pasted", "files", "web", "outlook", "teams"], help="Source bucket override. Defaults to pasted for --text, files for --file, and web for --url.")
    ingest.add_argument("--title", help="Human-readable source title")
    ingest.add_argument("--target-area", help="Create the curated note under knowledge/areas/<target-area>")
    ingest.add_argument("--target-file", help="Create or update a specific curated note under knowledge/areas/")
    ingest.add_argument("--review", action="store_true", help="Preview the planned update without writing files")
    ingest.add_argument("--no-embeddings", action="store_true", help="Skip Azure OpenAI embeddings while updating the local keyword index")
    ingest.add_argument("--sync-index", action="store_true", help="Wait for chunk indexing and embeddings before returning")
    ingest.add_argument("--no-commit", action="store_true", help="Write files without creating a Git commit")
    ingest.set_defaults(handler=handle_ingest)

    ask = sub.add_parser("ask", help="Ask a question against the knowledge base")
    ask.add_argument("question")
    ask.add_argument("--no-embeddings", action="store_true", help="Use keyword chunk retrieval without Azure OpenAI embeddings")
    ask.set_defaults(handler=handle_ask)

    edit = sub.add_parser("edit", help="Plan or apply a natural-language knowledge-base edit")
    edit.add_argument("instruction", help="Natural-language edit request, such as remove, update, append, rename, or move content")
    edit.add_argument("--apply", action="store_true", help="Apply the planned edit. Without this, GitBrain only previews the plan.")
    edit.add_argument("--top-k", type=int, default=8, help="Number of candidate notes to send to the LLM edit planner")
    edit.add_argument("--no-embeddings", action="store_true", help="Skip Azure OpenAI embeddings while updating the local keyword index")
    edit.add_argument("--sync-index", action="store_true", help="Wait for chunk indexing and embeddings before returning")
    edit.add_argument("--no-commit", action="store_true", help="Write files without creating a Git commit")
    edit.set_defaults(handler=handle_edit)
    return parser


def command_target(args: argparse.Namespace):
    return resolve_config(Path.cwd(), args.repo, args.kb)


def current_config() -> object:
    return load_config(Path.cwd()) or default_config(Path.cwd())


def handle_config_init(args: argparse.Namespace) -> int:
    config = load_config(Path.cwd()) or default_config(Path.cwd())
    path = save_config(Path.cwd(), config)
    print(f"Wrote config: {path}")
    return 0


def handle_config_show(args: argparse.Namespace) -> int:
    config = load_config(Path.cwd()) or default_config(Path.cwd())
    print(json.dumps(redacted_config_dict(config), indent=2))
    return 0


def handle_config_set_azure(args: argparse.Namespace) -> int:
    config = current_config()
    azure = AzureOpenAiConfig(
        auth_method=args.auth_method,
        endpoint=args.endpoint,
        api_key=args.api_key,
        chat_deployment=args.chat_deployment,
        embedding_deployment=args.embedding_deployment,
        api_version=args.api_version,
    )
    llm_provider = "azure_openai" if args.chat_deployment else config.llm_provider
    embedding_provider = "azure_openai" if args.embedding_deployment else config.embedding_provider
    path = save_config(Path.cwd(), config_with_azure(config, azure, llm_provider, embedding_provider))
    print(f"Updated Azure OpenAI config: {path}")
    return 0


def handle_auth_test(args: argparse.Namespace) -> int:
    config = load_config(Path.cwd()) or default_config(Path.cwd())
    azure = azure_with_env(config.azure_openai)
    if azure.auth_method == "azure_ad":
        try:
            token = get_azure_ad_token()
            print(f"Azure AD token: ok ({len(token)} chars)")
        except Exception as error:
            print(f"Azure AD token: failed - {error}")
            return 1
    else:
        print("Azure AD token: skipped (auth_method is api_key)")

    try:
        chat = load_llm_provider(Path.cwd())
        if chat:
            response = chat._chat_json("Return JSON only.", "Return a JSON object with ok set to true.")
            print(f"Chat deployment: ok ({response})")
        else:
            print("Chat deployment: skipped (no LLM provider configured)")
    except Exception as error:
        print(f"Chat deployment: failed - {error}")
        return 1

    try:
        embeddings = load_embedding_provider(Path.cwd())
        if embeddings:
            vector = embeddings.embed(["GitBrain auth test"])[0]
            print(f"Embedding deployment: ok ({len(vector)} dimensions)")
        else:
            print("Embedding deployment: skipped (no embedding provider configured)")
    except Exception as error:
        print(f"Embedding deployment: failed - {error}")
        return 1
    return 0


def handle_repo_use(args: argparse.Namespace) -> int:
    repo = Path(args.path).expanduser().resolve()
    if not repo.exists():
        raise SystemExit(f"Repository path does not exist: {repo}")
    if not (repo / ".git").exists():
        raise SystemExit(f"Path is not a Git repository. Run `git init` there or use `repo create`: {repo}")
    ensure_repo(repo / args.kb)
    save_config(Path.cwd(), config_with_repo(current_config(), repo, args.kb))
    print(f"Configured knowledge repository: {repo}")
    print(f"Knowledge base directory: {args.kb}")
    return 0


def handle_repo_create(args: argparse.Namespace) -> int:
    repo = Path(args.path).expanduser().resolve()
    created = ensure_git_repo(repo)
    if args.remote:
        set_git_remote(repo, args.remote)
    ensure_repo(repo / args.kb)
    save_config(Path.cwd(), config_with_repo(current_config(), repo, args.kb))
    print(f"{'Created' if created else 'Using existing'} Git repository: {repo}")
    print(f"Knowledge base directory: {args.kb}")
    if args.remote:
        print(f"Git remote origin: {args.remote}")
    return 0


def handle_repo_show(args: argparse.Namespace) -> int:
    config = load_config(Path.cwd())
    if not config:
        print(f"No configured knowledge repository. Default is current directory: {Path.cwd()}")
        print("Knowledge base directory: knowledge")
        return 0
    print(f"Configured knowledge repository: {config.repo_root}")
    print(f"Knowledge base directory: {config.kb_dir}")
    remote = get_git_remote(config.repo_root)
    if remote:
        print(f"Git remote origin: {remote}")
    return 0


def read_input(args: argparse.Namespace) -> tuple[str, str | None, str]:
    provided = [bool(args.text), bool(args.file), bool(args.url)]
    if sum(provided) != 1:
        raise SystemExit("Provide exactly one of --text, --file, or --url.")
    if args.text:
        return args.text, None, args.source_type or "pasted"
    if args.file:
        path = Path(args.file)
        return path.read_text(encoding="utf-8"), None, args.source_type or "files"
    text = fetch_url(args.url)
    return text, args.url, args.source_type or "web"


def handle_ingest(args: argparse.Namespace) -> int:
    if args.target_area and args.target_file:
        raise SystemExit("Use only one of --target-area or --target-file.")
    target = command_target(args)
    text, source_url, source_type = read_input(args)
    provider = require_llm_provider(Path.cwd(), "GitBrain ingest")
    result = ingest_text(
        repo_root=target.repo_root,
        text=text,
        source_type=source_type,
        source_title=args.title,
        source_url=source_url,
        kb_dir=target.kb_dir,
        commit=not args.no_commit,
        review=args.review,
        llm_provider=provider,
        use_embeddings=not args.no_embeddings,
        async_index=not args.sync_index,
        target_area=args.target_area,
        target_file=args.target_file,
    )
    if result.reviewed:
        print(result.action)
        return 0
    print(f"{result.action.title()} curated note: {result.curated_path}")
    print(f"Saved source: {result.source_path}")
    if result.plan_reason:
        print(f"Plan reason: {result.plan_reason}")
    if result.index_job_log:
        print(f"Index job: started ({result.index_job_log})")
    else:
        print(f"Indexed chunks: {result.indexed_chunks}")
    if result.index_error:
        print(f"Index warning: {result.index_error}")
        print("Knowledge was written. Run `python -m gitbrain.cli index rebuild --no-embeddings` to repair keyword indexing, or retry embeddings later.")
    print(f"Git commit: {'created' if result.committed else 'skipped'}")
    return 0


def handle_index_rebuild(args: argparse.Namespace) -> int:
    target = command_target(args)
    ensure_repo(target.repo_root / target.kb_dir)
    count = rebuild_index(target.repo_root, target.kb_dir, use_embeddings=not args.no_embeddings)
    print(f"Rebuilt local chunk index with {count} chunks.")
    return 0


def handle_index_status(args: argparse.Namespace) -> int:
    target = command_target(args)
    status = index_status(target.repo_root, target.kb_dir)
    print(f"Index path: {status['path']}")
    print(f"Exists: {'yes' if status['exists'] else 'no'}")
    print(f"Indexed files: {status['files']}")
    print(f"Chunks: {status['chunks']}")
    print(f"Embedded chunks: {status['embedded_chunks']}")
    print(f"sqlite-vec: {'available' if status['sqlite_vec'] else 'not installed'}")
    print(f"Vector index chunks: {status['vector_index_chunks']}")
    return 0


def handle_index_file(args: argparse.Namespace) -> int:
    target = command_target(args)
    kb_root = target.repo_root / target.kb_dir
    path = Path(args.path)
    curated_path = path if path.is_absolute() else kb_root / path
    try:
        count = index_curated_file(target.repo_root, target.kb_dir, curated_path, use_embeddings=not args.no_embeddings)
        message = f"Indexed {count} chunks for {curated_path}"
        print(message)
        if args.log:
            Path(args.log).write_text(message + "\n", encoding="utf-8")
    except Exception as error:
        if args.log:
            Path(args.log).write_text(str(error) + "\n", encoding="utf-8")
        raise
    return 0


def handle_index_jobs(args: argparse.Namespace) -> int:
    target = command_target(args)
    log = latest_job_log(target.repo_root, target.kb_dir)
    if not log:
        print("No background indexing jobs found.")
        return 0
    print(f"Latest job log: {log}")
    try:
        print(log.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        print(log.read_text(errors="replace"))
    return 0


def handle_ask(args: argparse.Namespace) -> int:
    target = command_target(args)
    provider = require_llm_provider(Path.cwd(), "GitBrain Q&A")
    answer = answer_question(
        repo_root=target.repo_root,
        question=args.question,
        kb_dir=target.kb_dir,
        llm_provider=provider,
        use_embeddings=not args.no_embeddings,
    )
    print(answer.text)
    if answer.citations:
        print("\nCitations:")
        for path in answer.citations:
            print(f"- {path}")
    return 0


def handle_edit(args: argparse.Namespace) -> int:
    target = command_target(args)
    provider = require_llm_provider(Path.cwd(), "GitBrain edit")
    result = apply_natural_language_edit(
        repo_root=target.repo_root,
        kb_dir=target.kb_dir,
        instruction=args.instruction,
        provider=provider,
        apply=args.apply,
        commit=not args.no_commit,
        top_k=args.top_k,
        use_embeddings=not args.no_embeddings,
        async_index=not args.sync_index,
    )
    if not result.applied:
        print(format_edit_preview(result.plan))
        return 0 if result.plan.operation != "needs_clarification" else 2
    print(f"Applied edit: {result.plan.operation}")
    if result.plan.target_path:
        print(f"Target: {result.plan.target_path}")
    if result.plan.new_path:
        print(f"New path: {result.plan.new_path}")
    if result.plan.reason:
        print(f"Plan reason: {result.plan.reason}")
    if result.index_job_logs:
        for log in result.index_job_logs:
            print(f"Index job: started ({log})")
    else:
        print(f"Indexed chunks: {result.indexed_chunks}")
    if result.index_error:
        print(f"Index warning: {result.index_error}")
    print(f"Git commit: {'created' if result.committed else 'skipped'}")
    return 0



def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
