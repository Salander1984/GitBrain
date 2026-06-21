from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CONFIG_DIR = ".gitbrain"
CONFIG_FILE = "config.json"


@dataclass(frozen=True)
class AzureOpenAiConfig:
    auth_method: str = "api_key"
    endpoint: str = ""
    api_key: str = ""
    chat_deployment: str = ""
    embedding_deployment: str = ""
    api_version: str = "2024-10-21"
    timeout_seconds: int = 120


@dataclass(frozen=True)
class GitBrainConfig:
    repo_root: Path
    kb_dir: str = "knowledge"
    llm_provider: str = ""
    embedding_provider: str = ""
    azure_openai: AzureOpenAiConfig = AzureOpenAiConfig()


def config_path(workspace_root: Path) -> Path:
    return workspace_root / CONFIG_DIR / CONFIG_FILE


def default_config(workspace_root: Path) -> GitBrainConfig:
    return GitBrainConfig(repo_root=workspace_root.resolve(), kb_dir="knowledge")


def _resolve_path(workspace_root: Path, value: str | None) -> Path:
    if not value:
        return workspace_root.resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = workspace_root / path
    return path.resolve()


def _azure_from_dict(data: dict[str, Any]) -> AzureOpenAiConfig:
    return AzureOpenAiConfig(
        auth_method=str(data.get("auth_method") or "api_key"),
        endpoint=str(data.get("endpoint") or ""),
        api_key=str(data.get("api_key") or ""),
        chat_deployment=str(data.get("chat_deployment") or data.get("deployment") or ""),
        embedding_deployment=str(data.get("embedding_deployment") or ""),
        api_version=str(data.get("api_version") or "2024-10-21"),
        timeout_seconds=int(data.get("timeout_seconds") or 120),
    )


def load_config(workspace_root: Path) -> GitBrainConfig | None:
    path = config_path(workspace_root)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    azure_data = data.get("azure_openai") if isinstance(data.get("azure_openai"), dict) else {}
    return GitBrainConfig(
        repo_root=_resolve_path(workspace_root, data.get("repo_root")),
        kb_dir=str(data.get("kb_dir") or "knowledge"),
        llm_provider=str(data.get("llm_provider") or ""),
        embedding_provider=str(data.get("embedding_provider") or ""),
        azure_openai=_azure_from_dict(azure_data),
    )


def config_to_dict(config: GitBrainConfig) -> dict[str, Any]:
    return {
        "repo_root": str(config.repo_root.resolve()),
        "kb_dir": config.kb_dir,
        "llm_provider": config.llm_provider,
        "embedding_provider": config.embedding_provider,
        "azure_openai": {
            "auth_method": config.azure_openai.auth_method,
            "endpoint": config.azure_openai.endpoint,
            "api_key": config.azure_openai.api_key,
            "chat_deployment": config.azure_openai.chat_deployment,
            "embedding_deployment": config.azure_openai.embedding_deployment,
            "api_version": config.azure_openai.api_version,
            "timeout_seconds": config.azure_openai.timeout_seconds,
        },
    }


def save_config(workspace_root: Path, config: GitBrainConfig) -> Path:
    path = config_path(workspace_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config_to_dict(config), indent=2) + "\n", encoding="utf-8")
    return path


def resolve_config(workspace_root: Path, repo_arg: str | None = None, kb_arg: str | None = None) -> GitBrainConfig:
    config = load_config(workspace_root) or default_config(workspace_root)
    repo_root = _resolve_path(workspace_root, repo_arg) if repo_arg else config.repo_root
    kb_dir = kb_arg or config.kb_dir
    return GitBrainConfig(
        repo_root=repo_root,
        kb_dir=kb_dir,
        llm_provider=config.llm_provider,
        embedding_provider=config.embedding_provider,
        azure_openai=config.azure_openai,
    )


def config_with_repo(config: GitBrainConfig, repo_root: Path, kb_dir: str) -> GitBrainConfig:
    return GitBrainConfig(
        repo_root=repo_root.resolve(),
        kb_dir=kb_dir,
        llm_provider=config.llm_provider,
        embedding_provider=config.embedding_provider,
        azure_openai=config.azure_openai,
    )


def config_with_azure(config: GitBrainConfig, azure: AzureOpenAiConfig, llm_provider: str, embedding_provider: str) -> GitBrainConfig:
    return GitBrainConfig(
        repo_root=config.repo_root,
        kb_dir=config.kb_dir,
        llm_provider=llm_provider,
        embedding_provider=embedding_provider,
        azure_openai=azure,
    )


def azure_with_env(config: AzureOpenAiConfig) -> AzureOpenAiConfig:
    return AzureOpenAiConfig(
        auth_method=os.environ.get("AZURE_OPENAI_AUTH_METHOD", config.auth_method).strip() or "api_key",
        endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", config.endpoint).strip(),
        api_key=os.environ.get("AZURE_OPENAI_API_KEY", config.api_key).strip(),
        chat_deployment=os.environ.get("AZURE_OPENAI_DEPLOYMENT", config.chat_deployment).strip(),
        embedding_deployment=os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", config.embedding_deployment).strip(),
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", config.api_version).strip() or "2024-10-21",
        timeout_seconds=int(os.environ.get("AZURE_OPENAI_TIMEOUT_SECONDS", str(config.timeout_seconds)).strip() or "120"),
    )


def redacted_config_dict(config: GitBrainConfig) -> dict[str, Any]:
    data = config_to_dict(config)
    api_key = data["azure_openai"].get("api_key")
    if api_key:
        data["azure_openai"]["api_key"] = "***"
    return data
