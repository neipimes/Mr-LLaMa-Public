from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field, model_validator


class LLMConfig(BaseModel):
    model: str = Field(default="qwen2.5-7b-instruct")
    base_url: str = Field(default="http://127.0.0.1:1234/v1")
    api_key: str = Field(default="lm-studio")
    embedding_model: str = Field(default="text-embedding-nomic-embed-text-v1.5")
    embedding_base_url: str | None = Field(default=None)
    embedding_api_key: str | None = Field(default=None)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    timeout_seconds: int = Field(default=120, ge=5)


class RuntimeConfig(BaseModel):
    runs_dir: str = Field(default="./runs")
    log_level: str = Field(default="INFO")
    debug_verbose: bool = Field(default=False)


class PentestConfig(BaseModel):
    max_steps: int = Field(default=40, ge=1)
    max_command_calls_per_cycle: int | None = Field(default=None, ge=0)
    command_timeout_seconds: int = Field(default=120, ge=5)
    enforce_allowed_command_prefixes: bool = Field(default=True)
    allow_destructive_commands: bool = Field(default=False)
    counterfactual_enforcement: bool = Field(default=True)
    allowed_command_prefixes: list[str] = Field(
        default_factory=lambda: [
            "nmap",
            "msfconsole",
            "searchsploit",
            "curl",
            "wget",
            "nikto",
            "nc",
            "netcat",
            "python",
            "python3",
            "bash",
            "sh",
            "ls",
            "cat",
            "grep",
            "find",
            "pwd",
            "whoami",
            "ip",
            "ifconfig",
            "ss",
            "netstat",
        ]
    )


class InstructorConfig(BaseModel):
    enabled: bool = Field(default=True)
    top_k: int = Field(default=3, ge=1)
    knowledge_files: list[str] = Field(default_factory=list)


class RAGConfig(BaseModel):
    enabled: bool = Field(default=True)
    source_files: list[str] = Field(default_factory=list)
    vectorstore_dir: str = Field(default="./rag_index")
    collection_name: str = Field(default="penheal_textbooks")
    chunk_size: int = Field(default=1200, ge=200)
    chunk_overlap: int = Field(default=200, ge=0)
    top_k: int = Field(default=4, ge=1)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    rebuild_on_start: bool = Field(default=False)
    force_rebuild: bool = Field(default=False)


class AttackGraphConfig(BaseModel):
    enabled: bool = Field(default=False)
    api_base_url: str = Field(default="http://localhost:7001")
    database_path: str = Field(default="./config/graph-database.json")
    similar_path_count: int = Field(default=3, ge=1)


class ResearcherConfig(BaseModel):
    enabled: bool = Field(default=True)
    retriever: str = Field(default="searx")
    searx_url: str | None = Field(default=None)
    report_source: str = Field(default="web")
    report_format: str = Field(default="APA")
    max_search_results_per_query: int = Field(default=5, ge=1)
    max_iterations: int = Field(default=3, ge=1)
    max_researcher_calls_per_cycle: int | None = Field(default=None, ge=0)
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    verbose: bool = Field(default=False)
    llm: ResearcherLLMConfig | None = Field(
        default=None,
        description="Optional Researcher-specific LLM settings. When set, these values override the top-level llm config for Researcher only.",
    )


class ResearcherLLMConfig(BaseModel):
    model: str | None = Field(default=None)
    base_url: str | None = Field(default=None)
    api_key: str | None = Field(default=None)
    embedding_model: str | None = Field(default=None)
    embedding_base_url: str | None = Field(default=None)
    embedding_api_key: str | None = Field(default=None)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    timeout_seconds: int | None = Field(default=None, ge=5)

class CoordinationConfig(BaseModel):
    strategy: str = Field(..., description="Coordination strategy name. Must be one of the registered strategies (e.g., 'deepagents', 'penheal', or 'mrllama').")
    roles: dict[str, list[str]] = Field(
        default_factory=lambda: {"planner": [], "executor": [], "summarizer": []},
        description="Optional per-role tool name lists. Empty list means full tool set.",
    )
    additional_planner_prompt_file: str | None = Field(
        default=None,
        description="Path to a .txt file appended to the Planner/Main coordinator system prompt.",
    )
    graceful_stop_enabled: bool = Field(
        default=True,
        description="Allow the operator to request a graceful stop via stdin.",
    )

class PenHealConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    pentest: PentestConfig = Field(default_factory=PentestConfig)
    instructor: InstructorConfig = Field(default_factory=InstructorConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    attackgraph: AttackGraphConfig = Field(default_factory=AttackGraphConfig)
    researcher: ResearcherConfig = Field(default_factory=ResearcherConfig)
    # Require explicit coordination configuration in user-provided config files.
    # Use None as the default so that validation forces the user to supply
    # a coordination.strategy value instead of silently falling back.
    coordination: CoordinationConfig | None = Field(default=None)

    @model_validator(mode="after")
    def validate_commands(self) -> "PenHealConfig":
        if self.pentest.enforce_allowed_command_prefixes and not self.pentest.allowed_command_prefixes:
            raise ValueError("pentest.allowed_command_prefixes cannot be empty")
        if self.rag.chunk_overlap >= self.rag.chunk_size:
            raise ValueError("rag.chunk_overlap must be smaller than rag.chunk_size")
        return self


    @model_validator(mode="after")
    def validate_coordination(self) -> "PenHealConfig":
        # Ensure coordination config exists and contains a strategy
        # The configuration file must include a coordination.strategy value.
        coord = self.coordination
        if coord is None:
            raise ValueError("coordination configuration missing: set coordination.strategy to a supported strategy")
        # Basic allowed-name check; registry will assert validity at runtime as well
        allowed = {"deepagents", "penheal", "mrllama", "solollm"}
        strategy = coord.strategy
        if not strategy:
            raise ValueError("coordination.strategy must be set to a supported strategy")
        if strategy not in allowed:
            raise ValueError(f"coordination.strategy must be one of {sorted(allowed)}; got '{strategy}'")
        return self

    def effective_researcher_llm(self) -> LLMConfig:
        researcher_llm = self.researcher.llm
        if researcher_llm is None:
            return self.llm

        merged_llm = self.llm.model_dump()
        merged_llm.update(researcher_llm.model_dump(exclude_none=True))
        return LLMConfig.model_validate(merged_llm)


def _deep_merge_dicts(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    config_path: str | None = None,
    overrides: dict[str, Any] | None = None,
    config_data: dict[str, Any] | None = None,
) -> PenHealConfig:
    resolved_config: dict[str, Any] = {}

    if config_data is not None:
        if not isinstance(config_data, dict):
            raise ValueError("config_data must be a dictionary when provided")
        resolved_config = dict(config_data)
    elif config_path:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as file:
            parsed = yaml.safe_load(file) or {}
            if not isinstance(parsed, dict):
                raise ValueError("Config file must contain a YAML object at the root")
            resolved_config = parsed

    if overrides:
        resolved_config = _deep_merge_dicts(resolved_config, overrides)

    return PenHealConfig.model_validate(resolved_config)
