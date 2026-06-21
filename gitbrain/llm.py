from __future__ import annotations

import json
import os
import shutil
import subprocess
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .config import AzureOpenAiConfig, azure_with_env, load_config
from .store import Note
from .text import slugify, summarize, title_from_text


ALLOWED_AREAS = {"decisions", "general", "people", "projects", "technical-notes"}
MAX_EXTRACT_CHARS = 64000
MAX_PLAN_CHARS = 64000


@dataclass(frozen=True)
class KnowledgeExtraction:
    title: str
    summary: str
    topics: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    suggested_area: str = "general"

    @property
    def tags(self) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for value in [*self.topics, *self.entities]:
            normalized = slugify(value, "").replace("-", " ").strip()
            if normalized and normalized not in seen:
                result.append(normalized)
                seen.add(normalized)
        return result[:12]


@dataclass(frozen=True)
class UpdatePlan:
    action: str
    target_path: str
    reason: str
    content: str
    merge_paths: list[str] = field(default_factory=list)
    title: str = ""


@dataclass(frozen=True)
class LlmAnswer:
    answer: str
    citations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EditPlan:
    operation: str
    target_path: str
    reason: str
    heading: str = ""
    content: str = ""
    new_path: str = ""


class LlmProvider(Protocol):
    def extract(self, text: str, source_title: str | None = None) -> KnowledgeExtraction: ...

    def plan_update(self, extraction: KnowledgeExtraction, text: str, candidates: list[Note], kb_root: Path) -> UpdatePlan: ...

    def answer(self, question: str, evidence: list[Note], kb_root: Path) -> LlmAnswer: ...

    def plan_edit(self, instruction: str, candidates: list[Note], kb_root: Path) -> EditPlan: ...


class EmbeddingProvider(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def load_llm_provider(workspace_root: Path | None = None) -> LlmProvider | None:
    config = load_config(workspace_root or Path.cwd())
    config_provider = config.llm_provider if config else ""
    provider = os.environ.get("GITBRAIN_LLM_PROVIDER", config_provider).strip().lower()
    if not provider:
        return None
    if provider != "azure_openai":
        raise RuntimeError(f"Unsupported GITBRAIN_LLM_PROVIDER: {provider}")
    azure = azure_with_env(config.azure_openai if config else AzureOpenAiConfig())
    return AzureOpenAiProvider.from_config(azure)


def require_llm_provider(workspace_root: Path | None = None, purpose: str = "GitBrain") -> LlmProvider:
    provider = load_llm_provider(workspace_root)
    if provider is None:
        raise RuntimeError(f"{purpose} requires an LLM provider. Configure Azure OpenAI with `python -m gitbrain.cli config set-azure ...`.")
    return provider


def load_embedding_provider(workspace_root: Path | None = None) -> EmbeddingProvider | None:
    config = load_config(workspace_root or Path.cwd())
    config_provider = config.embedding_provider if config else ""
    provider = os.environ.get("GITBRAIN_EMBEDDING_PROVIDER", config_provider).strip().lower()
    azure = azure_with_env(config.azure_openai if config else AzureOpenAiConfig())
    if not provider:
        if azure.embedding_deployment:
            provider = "azure_openai"
        else:
            return None
    if provider != "azure_openai":
        raise RuntimeError(f"Unsupported GITBRAIN_EMBEDDING_PROVIDER: {provider}")
    return AzureOpenAiEmbeddingProvider.from_config(azure)


def _as_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _json_from_text(text: str) -> dict[str, object]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("LLM response must be a JSON object")
    return value


def prompt_excerpt(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head_len = max_chars // 2
    tail_len = max_chars - head_len
    omitted = len(text) - max_chars
    return text[:head_len].rstrip() + f"\n\n[... omitted {omitted} characters ...]\n\n" + text[-tail_len:].lstrip()


class AzureOpenAiProvider:
    def __init__(
        self,
        endpoint: str,
        api_key: str,
        deployment: str,
        api_version: str,
        temperature: float = 0.1,
        auth_method: str = "api_key",
        timeout_seconds: int | None = None,
    ):
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.deployment = deployment
        self.api_version = api_version
        self.temperature = temperature
        self.auth_method = auth_method
        self.timeout_seconds = timeout_seconds or int(os.environ.get("AZURE_OPENAI_TIMEOUT_SECONDS", "120"))

    @classmethod
    def from_config(cls, config: AzureOpenAiConfig) -> "AzureOpenAiProvider":
        missing = [
            name
            for name, value in [
                ("azure_openai.endpoint", config.endpoint),
                ("azure_openai.chat_deployment", config.chat_deployment),
            ]
            if not value
        ]
        if config.auth_method == "api_key" and not config.api_key:
            missing.append("azure_openai.api_key")
        if missing:
            joined = ", ".join(missing)
            raise RuntimeError(f"Azure OpenAI provider is configured but missing: {joined}")
        return cls(
            config.endpoint,
            config.api_key,
            config.chat_deployment,
            config.api_version,
            auth_method=config.auth_method,
            timeout_seconds=config.timeout_seconds,
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.auth_method == "azure_ad":
            headers["Authorization"] = f"Bearer {get_azure_ad_token()}"
        elif self.auth_method == "api_key":
            headers["api-key"] = self.api_key
        else:
            raise RuntimeError(f"Unsupported Azure OpenAI auth_method: {self.auth_method}")
        return headers

    def _chat_json(self, system: str, user: str) -> dict[str, object]:
        deployment = urllib.parse.quote(self.deployment, safe="")
        url = f"{self.endpoint}/openai/deployments/{deployment}/chat/completions?api-version={self.api_version}"
        payload = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Azure OpenAI request failed: HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Azure OpenAI request failed before receiving a response. Endpoint: {self.endpoint}, "
                f"deployment: {self.deployment}, auth_method: {self.auth_method}. Detail: {error.reason}"
            ) from error
        except TimeoutError as error:
            raise RuntimeError(
                f"Azure OpenAI request timed out. Endpoint: {self.endpoint}, deployment: {self.deployment}."
            ) from error
        except socket.timeout as error:
            raise RuntimeError(
                f"Azure OpenAI request timed out. Endpoint: {self.endpoint}, deployment: {self.deployment}."
            ) from error
        data = json.loads(raw)
        content = data["choices"][0]["message"]["content"]
        return _json_from_text(content)

    def extract(self, text: str, source_title: str | None = None) -> KnowledgeExtraction:
        system = "You extract durable knowledge metadata into strict JSON for a Markdown knowledge base."
        user = """
Return one JSON object with these keys:
title, summary, topics, entities, decisions, action_items, suggested_area.
suggested_area must be one of: decisions, general, people, projects, technical-notes.
Keep title short and human-readable. Keep summary factual and brief for metadata only; do not use it as a substitute for the source details.
Do not invent facts.
""".strip()
        if source_title:
            user += f"\nPreferred title if suitable: {source_title}"
        user += f"\n\nSource text:\n{prompt_excerpt(text, MAX_EXTRACT_CHARS)}"
        data = self._chat_json(system, user)
        area = str(data.get("suggested_area") or "general").strip()
        if area not in ALLOWED_AREAS:
            area = "general"
        title = str(data.get("title") or source_title or title_from_text(text)).strip()
        summary = str(data.get("summary") or summarize(text)).strip()
        return KnowledgeExtraction(
            title=title,
            summary=summary,
            topics=_as_list(data.get("topics")),
            entities=_as_list(data.get("entities")),
            decisions=_as_list(data.get("decisions")),
            action_items=_as_list(data.get("action_items")),
            suggested_area=area,
        )

    def plan_update(self, extraction: KnowledgeExtraction, text: str, candidates: list[Note], kb_root: Path) -> UpdatePlan:
        system = "You reorganize knowledge into safe, comprehensive Markdown updates. Return strict JSON only."
        candidate_rows = []
        for note in candidates:
            rel = note.path.relative_to(kb_root).as_posix()
            candidate_rows.append({"path": rel, "title": note.title, "excerpt": summarize(note.body, 2)})
        user = f"""
Decide whether to update an existing note, create a new note, or merge related existing notes into one better note.
Return JSON with keys: action, target_path, reason, content, merge_paths, title.
action must be update_existing, create_new, or merge_existing.
For update_existing, target_path must exactly match one candidate path.
For create_new, target_path must be under areas/ and end in .md.
For merge_existing, merge_paths must list two or more candidate paths to consolidate; target_path can be one of those paths or a new path under areas/.
For merge_existing, title should be the improved human-readable title for the consolidated note.
content must be comprehensive Markdown that reorganizes the source knowledge into a clear hierarchy.
content must not include YAML frontmatter and must not start with a top-level # title; GitBrain adds those wrappers.
content should start directly with useful body content or section headings at level ## or deeper.
Do not summarize away details. Preserve specific facts, constraints, examples, decisions, caveats, names, dates, numbers, commands, links, and technical details from the source excerpt.
You may remove duplicate wording and obvious boilerplate, but do not omit source details merely to be concise.
Do not paste raw source text verbatim when structure can be improved; preserve the details while organizing them into useful sections and bullets.
Do not invent facts. Prefer merging when multiple candidates are substantially overlapping or fragmented and the new text ties them together.

Extraction:
{json.dumps(extraction.__dict__, ensure_ascii=True)}

Candidates:
{json.dumps(candidate_rows, ensure_ascii=True)}

Source text excerpt:
{prompt_excerpt(text, MAX_PLAN_CHARS)}
""".strip()
        data = self._chat_json(system, user)
        content = str(data.get("content") or "").strip() or prompt_excerpt(text, MAX_PLAN_CHARS).strip()
        return UpdatePlan(
            action=str(data.get("action") or "create_new").strip(),
            target_path=str(data.get("target_path") or "").strip(),
            reason=str(data.get("reason") or "No reason provided.").strip(),
            content=content,
            merge_paths=_as_list(data.get("merge_paths")),
            title=str(data.get("title") or "").strip(),
        )

    def answer(self, question: str, evidence: list[Note], kb_root: Path) -> LlmAnswer:
        system = "You answer only from provided Markdown evidence. Return strict JSON only."
        evidence_rows = []
        for note in evidence:
            evidence_rows.append(
                {
                    "path": note.path.relative_to(kb_root).as_posix(),
                    "title": note.title,
                    "content": note.body[:6000],
                }
            )
        user = f"""
Answer the question using only the evidence below.
Return JSON with keys: answer, citations.
citations must be a list of evidence paths used.
If the evidence is insufficient, answer exactly: I could not find enough evidence in the knowledge base to answer that.

Question: {question}

Evidence:
{json.dumps(evidence_rows, ensure_ascii=True)}
""".strip()
        data = self._chat_json(system, user)
        return LlmAnswer(answer=str(data.get("answer") or "").strip(), citations=_as_list(data.get("citations")))

    def plan_edit(self, instruction: str, candidates: list[Note], kb_root: Path) -> EditPlan:
        system = "You plan safe edits to a Markdown knowledge base. Return strict JSON only."
        candidate_rows = []
        for note in candidates:
            candidate_rows.append(
                {
                    "path": note.path.relative_to(kb_root).as_posix(),
                    "title": note.title,
                    "content_excerpt": prompt_excerpt(note.body, 5000),
                }
            )
        user = f"""
Plan exactly one safe edit operation for the user's instruction.
Allowed operations: append_section, update_section, remove_section, remove_file, rename_file, move_file.
Return JSON with keys: operation, target_path, reason, heading, content, new_path.
target_path and new_path must be under areas/ and end in .md when present.
For remove_section and update_section, heading must be the exact Markdown heading title to edit.
For append_section, heading is the heading to append under or create; content is Markdown body.
For update_section, content is the replacement Markdown body for that heading.
For rename_file and move_file, new_path is required.
Do not invent facts. If the request is ambiguous, choose operation "needs_clarification" and explain why in reason.

Instruction:
{instruction}

Candidate notes:
{json.dumps(candidate_rows, ensure_ascii=True)}
""".strip()
        data = self._chat_json(system, user)
        return EditPlan(
            operation=str(data.get("operation") or "needs_clarification").strip(),
            target_path=str(data.get("target_path") or "").strip(),
            reason=str(data.get("reason") or "No reason provided.").strip(),
            heading=str(data.get("heading") or "").strip(),
            content=str(data.get("content") or "").strip(),
            new_path=str(data.get("new_path") or "").strip(),
        )


class AzureOpenAiEmbeddingProvider:
    def __init__(
        self,
        endpoint: str,
        api_key: str,
        deployment: str,
        api_version: str,
        auth_method: str = "api_key",
        timeout_seconds: int | None = None,
    ):
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.deployment = deployment
        self.api_version = api_version
        self.auth_method = auth_method
        self.timeout_seconds = timeout_seconds or int(os.environ.get("AZURE_OPENAI_TIMEOUT_SECONDS", "120"))

    @classmethod
    def from_config(cls, config: AzureOpenAiConfig) -> "AzureOpenAiEmbeddingProvider":
        missing = [
            name
            for name, value in [
                ("azure_openai.endpoint", config.endpoint),
                ("azure_openai.embedding_deployment", config.embedding_deployment),
            ]
            if not value
        ]
        if config.auth_method == "api_key" and not config.api_key:
            missing.append("azure_openai.api_key")
        if missing:
            joined = ", ".join(missing)
            raise RuntimeError(f"Azure OpenAI embeddings are configured but missing: {joined}")
        return cls(
            config.endpoint,
            config.api_key,
            config.embedding_deployment,
            config.api_version,
            auth_method=config.auth_method,
            timeout_seconds=config.timeout_seconds,
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.auth_method == "azure_ad":
            headers["Authorization"] = f"Bearer {get_azure_ad_token()}"
        elif self.auth_method == "api_key":
            headers["api-key"] = self.api_key
        else:
            raise RuntimeError(f"Unsupported Azure OpenAI auth_method: {self.auth_method}")
        return headers

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        deployment = urllib.parse.quote(self.deployment, safe="")
        url = f"{self.endpoint}/openai/deployments/{deployment}/embeddings?api-version={self.api_version}"
        payload = {"input": texts}
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Azure OpenAI embedding request failed: HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Azure OpenAI embedding request failed before receiving a response. Endpoint: {self.endpoint}, "
                f"deployment: {self.deployment}, auth_method: {self.auth_method}. Detail: {error.reason}"
            ) from error
        except TimeoutError as error:
            raise RuntimeError(
                f"Azure OpenAI embedding request timed out. Endpoint: {self.endpoint}, deployment: {self.deployment}."
            ) from error
        except socket.timeout as error:
            raise RuntimeError(
                f"Azure OpenAI embedding request timed out. Endpoint: {self.endpoint}, deployment: {self.deployment}."
            ) from error
        data = json.loads(raw)
        rows = sorted(data.get("data", []), key=lambda row: row.get("index", 0))
        return [[float(value) for value in row.get("embedding", [])] for row in rows]


def get_azure_ad_token() -> str:
    env_token = os.environ.get("AZURE_OPENAI_ACCESS_TOKEN", "").strip()
    if env_token:
        return env_token

    azure_cli_error = ""
    for az_command in azure_cli_candidates():
        try:
            result = subprocess.run(
                [az_command, "account", "get-access-token", "--scope", "https://cognitiveservices.azure.com/.default", "--query", "accessToken", "-o", "tsv"],
                check=False,
                capture_output=True,
                text=True,
                timeout=20,
            )
        except FileNotFoundError as error:
            azure_cli_error = str(error)
            continue
        except subprocess.TimeoutExpired:
            azure_cli_error = f"{az_command}: timed out while requesting an access token"
            continue
        if result.returncode == 0:
            token = result.stdout.strip()
            if token:
                return token
            azure_cli_error = f"{az_command}: Azure CLI returned an empty token"
        else:
            azure_cli_error = f"{az_command}: {result.stderr.strip() or result.stdout.strip()}"

    powershell_command = (
        "$WarningPreference = 'SilentlyContinue'; "
        "$token = Get-AzAccessToken -ResourceUrl 'https://cognitiveservices.azure.com' -WarningAction SilentlyContinue; "
        "if ($token.Token -is [System.Security.SecureString]) { "
        "$bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($token.Token); "
        "try { $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) } finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) } "
        "} else { $plain = $token.Token }; "
        "Write-Output ('GITBRAIN_TOKEN:' + $plain)"
    )
    try:
        ps_result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", powershell_command],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except FileNotFoundError:
        ps_result = None
    except subprocess.TimeoutExpired:
        ps_result = None

    if ps_result and ps_result.returncode == 0 and ps_result.stdout.strip():
        token = parse_powershell_token_output(ps_result.stdout)
        if token:
            return token

    powershell_error = ""
    if ps_result:
        powershell_error = ps_result.stderr.strip() or ps_result.stdout.strip()

    raise RuntimeError(
        "Azure AD authentication failed. Options: install Azure CLI and run `az login`, "
        "install Azure PowerShell and run `Connect-AzAccount`, or set AZURE_OPENAI_ACCESS_TOKEN. "
        f"Azure CLI detail: {azure_cli_error}. Azure PowerShell detail: {powershell_error}."
    )


def parse_powershell_token_output(output: str) -> str:
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("GITBRAIN_TOKEN:"):
            return stripped.removeprefix("GITBRAIN_TOKEN:").strip()
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if stripped.startswith("ey") and " " not in stripped:
            return stripped
    return ""


def azure_cli_candidates() -> list[str]:
    candidates = []
    configured = os.environ.get("AZURE_CLI_PATH", "").strip()
    if configured:
        candidates.append(configured)
    for name in ["az", "az.cmd", "az.exe"]:
        resolved = shutil.which(name)
        if resolved:
            candidates.append(resolved)
        candidates.append(name)
    seen = set()
    result = []
    for candidate in candidates:
        normalized = candidate.lower()
        if normalized not in seen:
            result.append(candidate)
            seen.add(normalized)
    return result
