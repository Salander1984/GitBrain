from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import service


JSONRPC_VERSION = "2.0"
SERVER_INFO = {"name": "gitbrain", "version": "0.1.0"}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]


def optional_common_properties() -> dict[str, Any]:
    return {
        "workspace_root": {"type": "string", "description": "Workspace containing .gitbrain/config.json."},
        "repo": {"type": "string", "description": "Knowledge repo override."},
        "kb": {"type": "string", "description": "Knowledge directory override."},
    }


def as_path(value: object) -> Path | None:
    if value is None or str(value).strip() == "":
        return None
    return Path(str(value)).expanduser().resolve()


def common_kwargs(args: dict[str, Any]) -> dict[str, Any]:
    return {
        "workspace_root": as_path(args.get("workspace_root")),
        "repo": str(args["repo"]) if args.get("repo") else None,
        "kb": str(args["kb"]) if args.get("kb") else None,
    }


def bool_arg(args: dict[str, Any], name: str, default: bool = False) -> bool:
    value = args.get(name, default)
    return bool(value)


def int_arg(args: dict[str, Any], name: str, default: int) -> int:
    value = args.get(name, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def text_response(data: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": service.json_text(data)}]}


def tool_schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    merged = {**properties, **optional_common_properties()}
    return {"type": "object", "properties": merged, "required": required or []}


def build_tools() -> dict[str, Tool]:
    tools = [
        Tool(
            "gitbrain_config_show",
            "Show GitBrain local configuration with secrets redacted.",
            tool_schema({}),
            lambda args: service.config_show(common_kwargs(args).get("workspace_root")),
        ),
        Tool(
            "gitbrain_repo_show",
            "Show the configured knowledge repository and knowledge base directory.",
            tool_schema({}),
            lambda args: service.repo_show(**common_kwargs(args)),
        ),
        Tool(
            "gitbrain_ingest_text",
            "Ingest pasted text into the Git-backed knowledge base using Azure OpenAI planning.",
            tool_schema(
                {
                    "text": {"type": "string", "description": "Text to ingest."},
                    "title": {"type": "string", "description": "Optional source title."},
                    "source_type": {"type": "string", "enum": ["pasted", "files", "web", "outlook", "teams"], "default": "pasted"},
                    "project": {"type": "string", "description": "Project name; writes under areas/projects/<slug>/."},
                    "target_area": {"type": "string", "description": "Area path under knowledge/areas/, such as projects/gitbrain."},
                    "target_file": {"type": "string", "description": "Optional curated Markdown path under knowledge/areas/."},
                    "review": {"type": "boolean", "default": False},
                    "no_commit": {"type": "boolean", "default": False},
                    "no_embeddings": {"type": "boolean", "default": False},
                    "sync_index": {"type": "boolean", "default": False},
                },
                ["text"],
            ),
            lambda args: service.ingest_text_tool(
                text=str(args.get("text", "")),
                title=args.get("title"),
                source_type=str(args.get("source_type") or "pasted"),
                target_area=args.get("target_area"),
                target_file=args.get("target_file"),
                project=args.get("project"),
                review=bool_arg(args, "review"),
                no_commit=bool_arg(args, "no_commit"),
                no_embeddings=bool_arg(args, "no_embeddings"),
                sync_index=bool_arg(args, "sync_index"),
                **common_kwargs(args),
            ),
        ),
        Tool(
            "gitbrain_ingest_file",
            "Ingest a UTF-8 text or Markdown file into the knowledge base.",
            tool_schema(
                {
                    "path": {"type": "string", "description": "Local file path to ingest."},
                    "title": {"type": "string"},
                    "source_type": {"type": "string", "enum": ["pasted", "files", "web", "outlook", "teams"], "default": "files"},
                    "project": {"type": "string", "description": "Project name; writes under areas/projects/<slug>/."},
                    "target_area": {"type": "string", "description": "Area path under knowledge/areas/, such as projects/gitbrain."},
                    "target_file": {"type": "string"},
                    "review": {"type": "boolean", "default": False},
                    "no_commit": {"type": "boolean", "default": False},
                    "no_embeddings": {"type": "boolean", "default": False},
                    "sync_index": {"type": "boolean", "default": False},
                },
                ["path"],
            ),
            lambda args: service.ingest_file_tool(
                path=str(args.get("path", "")),
                title=args.get("title"),
                source_type=str(args.get("source_type") or "files"),
                target_area=args.get("target_area"),
                target_file=args.get("target_file"),
                project=args.get("project"),
                review=bool_arg(args, "review"),
                no_commit=bool_arg(args, "no_commit"),
                no_embeddings=bool_arg(args, "no_embeddings"),
                sync_index=bool_arg(args, "sync_index"),
                **common_kwargs(args),
            ),
        ),
        Tool(
            "gitbrain_ingest_url",
            "Fetch and ingest a web page URL into the knowledge base.",
            tool_schema(
                {
                    "url": {"type": "string"},
                    "title": {"type": "string"},
                    "project": {"type": "string", "description": "Project name; writes under areas/projects/<slug>/."},
                    "target_area": {"type": "string", "description": "Area path under knowledge/areas/, such as projects/gitbrain."},
                    "target_file": {"type": "string"},
                    "review": {"type": "boolean", "default": False},
                    "no_commit": {"type": "boolean", "default": False},
                    "no_embeddings": {"type": "boolean", "default": False},
                    "sync_index": {"type": "boolean", "default": False},
                },
                ["url"],
            ),
            lambda args: service.ingest_url_tool(
                url=str(args.get("url", "")),
                title=args.get("title"),
                target_area=args.get("target_area"),
                target_file=args.get("target_file"),
                project=args.get("project"),
                review=bool_arg(args, "review"),
                no_commit=bool_arg(args, "no_commit"),
                no_embeddings=bool_arg(args, "no_embeddings"),
                sync_index=bool_arg(args, "sync_index"),
                **common_kwargs(args),
            ),
        ),
        Tool(
            "gitbrain_ask",
            "Ask a question against the GitBrain knowledge base with citations.",
            tool_schema(
                {
                    "question": {"type": "string"},
                    "no_embeddings": {"type": "boolean", "default": False},
                },
                ["question"],
            ),
            lambda args: service.ask_tool(
                question=str(args.get("question", "")),
                no_embeddings=bool_arg(args, "no_embeddings"),
                **common_kwargs(args),
            ),
        ),
        Tool(
            "gitbrain_edit",
            "Plan or apply a natural-language knowledge-base edit. Preview is default; set apply true to write files.",
            tool_schema(
                {
                    "instruction": {"type": "string"},
                    "apply": {"type": "boolean", "default": False},
                    "top_k": {"type": "integer", "default": 8},
                    "no_commit": {"type": "boolean", "default": False},
                    "no_embeddings": {"type": "boolean", "default": False},
                    "sync_index": {"type": "boolean", "default": False},
                },
                ["instruction"],
            ),
            lambda args: service.edit_tool(
                instruction=str(args.get("instruction", "")),
                apply=bool_arg(args, "apply"),
                top_k=int_arg(args, "top_k", 8),
                no_commit=bool_arg(args, "no_commit"),
                no_embeddings=bool_arg(args, "no_embeddings"),
                sync_index=bool_arg(args, "sync_index"),
                **common_kwargs(args),
            ),
        ),
        Tool(
            "gitbrain_index_status",
            "Show local SQLite and vector index status.",
            tool_schema({}),
            lambda args: service.index_status_tool(**common_kwargs(args)),
        ),
        Tool(
            "gitbrain_index_rebuild",
            "Rebuild the local chunk and embedding index from curated Markdown notes.",
            tool_schema({"no_embeddings": {"type": "boolean", "default": False}}),
            lambda args: service.index_rebuild_tool(no_embeddings=bool_arg(args, "no_embeddings"), **common_kwargs(args)),
        ),
    ]
    return {tool.name: tool for tool in tools}


TOOLS = build_tools()


def list_tools_result() -> dict[str, Any]:
    return {
        "tools": [
            {
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.input_schema,
            }
            for tool in TOOLS.values()
        ]
    }


def handle_request(request: dict[str, Any]) -> dict[str, Any] | None:
    method = request.get("method")
    request_id = request.get("id")
    try:
        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            }
        elif method == "notifications/initialized":
            return None
        elif method == "tools/list":
            result = list_tools_result()
        elif method == "tools/call":
            params = request.get("params") if isinstance(request.get("params"), dict) else {}
            name = str(params.get("name") or "")
            args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            if name not in TOOLS:
                raise ValueError(f"Unknown tool: {name}")
            result = text_response(TOOLS[name].handler(args))
        else:
            return error_response(request_id, -32601, f"Method not found: {method}")
        if request_id is None:
            return None
        return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}
    except Exception as error:
        if request_id is None:
            return None
        return error_response(request_id, -32000, str(error))


def error_response(request_id: object, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": {"code": code, "message": message}}


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as error:
            response = error_response(None, -32700, str(error))
        else:
            response = handle_request(request) if isinstance(request, dict) else error_response(None, -32600, "Invalid request")
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
