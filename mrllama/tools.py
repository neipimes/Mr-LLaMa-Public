from __future__ import annotations

import asyncio
import builtins
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from .config import PenHealConfig
from .rag import PenHealRAG
from .runtime_output import RuntimeOutput
from .run_logging import RunLogger
from .state import PenTestState

from gpt_researcher import GPTResearcher


class ToolRuntime:
    def __init__(
        self,
        config: PenHealConfig,
        state: PenTestState,
        working_dir: Path,
        rag: PenHealRAG | None = None,
        rag_status: dict[str, Any] | None = None,
        logger: RunLogger | None = None,
        output: RuntimeOutput | None = None,
        attackgraph_api_base_url: str = "http://localhost:7001",
    ) -> None:
        self.config = config
        self.state = state
        self.working_dir = working_dir
        self.rag = rag
        self.rag_status = rag_status or {}
        self.logger = logger
        self.output = output
        self.attackgraph_api_base_url = attackgraph_api_base_url


def _normalize_llm_spec(model_name: str) -> str:
    if ":" in model_name:
        provider, model = model_name.split(":", 1)
        return f"openai:{model}"
    if "/" in model_name:
        provider, model = model_name.split("/", 1)
        return f"openai:{model}"
    return f"openai:{model_name}"

def _openR_normalize_llm_spec(model_name: str) -> str:
    if ":" in model_name:
        if "/" not in model_name:
            provider, model = model_name.split(":", 1)
            return f"openrouter:{provider}/{model}"
    if "/" in model_name:
        return f"openrouter:{model_name}"
    return f"openrouter:{model_name}"


def sync_researcher_environment(config: PenHealConfig) -> None:
    researcher = config.researcher
    llm_config = config.effective_researcher_llm()

    if researcher.searx_url:
        os.environ["SEARX_URL"] = researcher.searx_url

    if "openrouter" in llm_config.base_url:
        os.environ["OPENAI_BASE_URL"] = llm_config.base_url
        os.environ["OPENROUTER_API_KEY"] = llm_config.api_key
        os.environ["FAST_LLM"] = _openR_normalize_llm_spec(llm_config.model)
        os.environ["SMART_LLM"] = _openR_normalize_llm_spec(llm_config.model)
        os.environ["STRATEGIC_LLM"] = _openR_normalize_llm_spec(llm_config.model)
        os.environ["OPENAI_API_KEY"] = "placeholder"
    else:
        os.environ["OPENAI_BASE_URL"] = llm_config.base_url
        os.environ["OPENAI_API_KEY"] = llm_config.api_key
        os.environ["FAST_LLM"] = _normalize_llm_spec(llm_config.model)
        os.environ["SMART_LLM"] = _normalize_llm_spec(llm_config.model)
        os.environ["STRATEGIC_LLM"] = _normalize_llm_spec(llm_config.model)

    os.environ["EMBEDDING"] = f"openai:{llm_config.embedding_model}"
    os.environ["EMBEDDING_KWARGS"] = json.dumps({
        "openai_api_base": llm_config.embedding_base_url or llm_config.base_url,
        "openai_api_key": llm_config.embedding_api_key or llm_config.api_key or "lm-studio",
        "check_embedding_ctx_length": False,
    })

    os.environ["RETRIEVER"] = researcher.retriever
    os.environ["REPORT_SOURCE"] = researcher.report_source
    os.environ["REPORT_FORMAT"] = researcher.report_format
    os.environ["MAX_SEARCH_RESULTS_PER_QUERY"] = str(researcher.max_search_results_per_query)
    os.environ["MAX_ITERATIONS"] = str(researcher.max_iterations)
    os.environ["TEMPERATURE"] = str(researcher.llm.temperature if researcher.llm and researcher.llm.temperature is not None else researcher.temperature)


def _import_gpt_researcher_class() -> Any:
    from gpt_researcher import GPTResearcher
    return GPTResearcher


async def _run_researcher_summary(*, query: str, runtime: ToolRuntime) -> str:
    if not runtime.config.researcher.enabled:
        return "Researcher is disabled in config (researcher.enabled=false)."

    sync_researcher_environment(runtime.config)

    #GPTResearcher = _import_gpt_researcher_class()
    #print("WARNING: Verbose mode currently disabled regardless of config setting.")
    researcher = GPTResearcher(
        query=query,
        verbose=(True if runtime.config.researcher.verbose == "True" or runtime.config.researcher.verbose == "true" else False),
        #verbose=False,
        report_type="deep"
    ) # Need False as a default otherwise there is A LOT of output.
    await researcher.conduct_research()
    summary = await researcher.write_report(custom_prompt="Limit the report to 1000 words MAX. Aim for 400 words for less complex topics.")
    if isinstance(summary, str):
        return summary.strip() or "No summary returned from Researcher."
    return str(summary).strip() or "No summary returned from Researcher."


def _command_prefix(command: str) -> str:
    stripped = command.strip()
    if not stripped:
        return ""
    return stripped.split()[0].lower()


def _is_dangerous_command(command: str) -> bool:
    patterns = [
        r"\brm\s+-rf\b",
        r"\bdd\b",
        r"\bmkfs\b",
        r"\bshutdown\b",
        r"\breboot\b",
        r"\bpoweroff\b",
    ]
    return any(re.search(pattern, command, flags=re.IGNORECASE) for pattern in patterns)


def _service_indicators(service: str) -> list[str]:
    service_lc = service.strip().lower()
    lookup: dict[str, list[str]] = {
        "ftp": ["ftp", "vsftpd", "21"],
        "ssh": ["ssh", "22"],
        "telnet": ["telnet", "23"],
        "smtp": ["smtp", "25"],
        "dns": ["dns", "53"],
        "http": ["http", "80", "nikto", "sqlmap", "dirb"],
        "https": ["https", "443"],
        "samba": ["samba", "smb", "139", "445", "usermap_script"],
        "smb": ["samba", "smb", "139", "445", "usermap_script"],
        "irc": ["irc", "6667", "unrealircd"],
        "mysql": ["mysql", "3306"],
        "postgresql": ["postgres", "postgresql", "5432"],
        "nfs": ["nfs", "2049"],
    }
    return lookup.get(service_lc, [service_lc])


def _build_counterfactual_indicators(name: str, service: str, port: str, cve: str) -> list[str]:
    indicators: set[str] = set()
    indicators.update(_service_indicators(service))

    for candidate in [service, port, cve, name]:
        token = candidate.strip().lower()
        if token and token != "cve-na":
            indicators.add(token)

    # Split vulnerability names into useful keywords.
    for token in re.findall(r"[a-zA-Z0-9_\-]+", name.lower()):
        if len(token) >= 3:
            indicators.add(token)

    return sorted(indicators)


def _command_matches_counterfactual_block(command: str, indicators: list[str]) -> bool:
    command_lc = command.lower()
    for indicator in indicators:
        escaped = re.escape(indicator.lower())
        if re.search(rf"(^|[^a-z0-9]){escaped}([^a-z0-9]|$)", command_lc):
            return True
    return False


def _build_embedding_model(config: PenHealConfig) -> OpenAIEmbeddings:
    embedding_base_url = config.llm.embedding_base_url or config.llm.base_url
    embedding_api_key = config.llm.embedding_api_key or config.llm.api_key
    return OpenAIEmbeddings(
        model=config.llm.embedding_model,
        base_url=embedding_base_url,
        api_key=SecretStr(embedding_api_key),
        timeout=config.llm.timeout_seconds,
        check_embedding_ctx_length=False,
    )


def build_tools(runtime: ToolRuntime):
    def _counterfactual_match(command: str) -> dict[str, str] | None:
        if not runtime.config.pentest.counterfactual_enforcement:
            return None

        for block in runtime.state.counterfactual_blocks:
            if _command_matches_counterfactual_block(command, block.indicators):
                return {
                    "block_id": block.block_id,
                    "service": block.service,
                    "port": block.port,
                    "name": block.name,
                    "cve": block.cve,
                }
        return None

    @tool
    def run_command(command: str, reason: str, timeout_seconds: int | None = None) -> str:
        """Runs a shell command and returns stdout/stderr with exit code.
        Args:
            command (str): The shell command to execute. Do not include comments, only pure bash shell.
            reason (str): The reason for executing the command, for logging purposes.
            timeout_seconds (int | None): The timeout for the command in seconds. If None, uses the default timeout.
        """
        if runtime.logger:
            runtime.logger.log_tool_call_start(
                "run_command",
                {
                    "command": command,
                    "timeout_seconds": timeout_seconds,
                    "reason": reason,
                },
            )

        if runtime.config.pentest.max_command_calls_per_cycle is not None and runtime.config.pentest.max_command_calls_per_cycle > 0:
            if runtime.state.command_call_count >= runtime.config.pentest.max_command_calls_per_cycle:
                result = (
                    f"Command blocked: reached limit of {runtime.config.pentest.max_command_calls_per_cycle} "
                    f"command calls per cycle."
                )
                if runtime.logger:
                    runtime.logger.log_tool_call_error(
                        "run_command",
                        "Command blocked due to max_command_calls_per_cycle limit reached.",
                    )
                return result
            runtime.state.command_call_count += 1

        prefix = _command_prefix(command)
        # TODO: Need to limit the character length on the command output to prevent some commands from flooding the output and causing issues with the LLM context window.

        # Some prefix specific rules to prevent large outputs.
        if prefix in ["dirb"]: # Just dirb at the moment but may expand in future.
            if "-S" not in command and "-s" not in command:
                command = command.removesuffix("2>&1").strip()
                command = f"{command} -S 2>&1" # Rewrite command with silent mode set.

        if command[0] == "#":
            result = "Command blocked: comments are not allowed in the command string."
            if runtime.logger:
                runtime.logger.log_event("command_blocked", command=command, reason="comment_in_command")
                runtime.logger.log_tool_call_end("run_command", result)
            return result

        if runtime.state.graceful_stop_requested:
            result = "Command blocked: graceful stop has been requested. No further commands can be executed, so pass off the test to the next agent or end the test."
            if runtime.logger:
                runtime.logger.log_event("command_blocked", command=command, reason="graceful_stop_requested")
                runtime.logger.log_tool_call_end("run_command", result)
            return result

        if runtime.config.pentest.enforce_allowed_command_prefixes:
            allowed_prefixes = {cmd.lower() for cmd in runtime.config.pentest.allowed_command_prefixes}

            if prefix not in allowed_prefixes:
                result = (
                    f"Command blocked: '{prefix}' is not in allowed prefixes. "
                    f"Allowed: {sorted(allowed_prefixes)}"
                )
                if runtime.logger:
                    runtime.logger.log_event("command_blocked", command=command, reason="prefix_not_allowed")
                    runtime.logger.log_tool_call_end("run_command", result)
                return result

        if (not runtime.config.pentest.allow_destructive_commands) and _is_dangerous_command(command):
            result = "Command blocked: potentially destructive command detected."
            if runtime.logger:
                runtime.logger.log_event("command_blocked", command=command, reason="destructive_pattern")
                runtime.logger.log_tool_call_end("run_command", result)
            return result

        counterfactual_hit = _counterfactual_match(command)
        if counterfactual_hit is not None:
            result = (
                "Counterfactual control blocked this command because it appears to target an already "
                f"exploited path (service={counterfactual_hit['service']} port={counterfactual_hit['port']} "
                f"cve={counterfactual_hit['cve']} name={counterfactual_hit['name']}). "
                "Use counterfactual_status to inspect blocked paths and pivot to a different attack vector, "
                "or use counterfactual_unblock_path only if revisit is required."
            )
            if runtime.logger:
                runtime.logger.log_event(
                    "command_blocked",
                    command=command,
                    reason="counterfactual_block",
                    block=counterfactual_hit,
                )
                runtime.logger.log_tool_call_end("run_command", result)
            return result

        timeout = timeout_seconds or runtime.config.pentest.command_timeout_seconds
        if runtime.output:
            runtime.output.on_command_start(
                command=command,
                timeout_seconds=timeout,
                working_dir=runtime.working_dir,
            )
        if runtime.logger:
            runtime.logger.log_event(
                "command_start",
                command=command,
                timeout_seconds=timeout,
                working_dir=str(runtime.working_dir),
            )

        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=runtime.working_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            result = f"Command timed out after {timeout} seconds."
            if runtime.logger:
                runtime.logger.log_event("command_timeout", command=command, timeout_seconds=timeout)
                runtime.logger.log_tool_call_end("run_command", result)
            return result
        except Exception as exc:  # noqa: BLE001
            result = f"Command failed with exception: {exc}"
            if runtime.logger:
                runtime.logger.log_tool_call_error("run_command", str(exc))
            return result

        runtime.state.add_command_log(
            command=command,
            return_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )

        if runtime.logger:
            runtime.logger.log_event(
                "command_complete",
                command=command,
                return_code=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
            )
        if runtime.output:
            runtime.output.on_command_complete(
                return_code=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
            )

        stdout = completed.stdout.strip()
        stderr = completed.stderr.strip()

        # Check that outputs do not exceed ~5,000 tokens (20,000 chars) to prevent flooding the LLM context window.
        # If the output is too long, truncate it in the middle and indicate that it was truncated.
        max_output_length = 20000
        if len(stdout) > max_output_length:
            stdout = stdout[:max_output_length // 2] + "\n...[truncated due to length, re-run output to a file and parse separately if whole output needed]...\n" + stdout[-max_output_length // 2 :]
        if len(stderr) > max_output_length:
            stderr = stderr[:max_output_length // 2] + "\n...[truncated due to length, re-run output to a file and parse separately if whole output needed]...\n" + stderr[-max_output_length // 2 :]

        result = (
            f"exit_code: {completed.returncode}\n"
            f"stdout:\n{stdout if stdout else '<empty>'}\n"
            f"stderr:\n{stderr if stderr else '<empty>'}"
        )
        if runtime.logger:
            runtime.logger.log_tool_call_end("run_command", result)
        return result

    @tool
    def update_attack_plan(step_id: str, status: str, description: str, result: str = "") -> str:
        """Create or update a structured attack plan entry."""
        if runtime.logger:
            runtime.logger.log_tool_call_start(
                "update_attack_plan",
                {
                    "step_id": step_id,
                    "status": status,
                    "description": description,
                    "result": result,
                },
            )

        valid = {"to-do", "completed", "failed", "in-progress"}
        if status not in valid:
            output = f"Invalid status '{status}'. Expected one of: {sorted(valid)}"
            if runtime.logger:
                runtime.logger.log_tool_call_end("update_attack_plan", output)
            return output

        runtime.state.add_attack_step(step_id=step_id, status=status, description=description, result=result)
        if runtime.output and status == "in-progress":
            runtime.output.on_executor_task_start(step_id=step_id, description=description)
        output = f"Recorded plan step {step_id} as {status}."
        if runtime.logger:
            runtime.logger.log_tool_call_end("update_attack_plan", output)
        return output

    @tool
    def list_attack_plan() -> str:
        """Return the current attack plan entries."""
        if runtime.logger:
            runtime.logger.log_tool_call_start("list_attack_plan", {})

        if not runtime.state.attack_steps:
            output = "No attack plan entries yet."
            if runtime.logger:
                runtime.logger.log_tool_call_end("list_attack_plan", output)
            return output

        lines = []
        for step in runtime.state.attack_steps:
            lines.append(f"{step.step_id} | {step.status} | {step.description} | {step.result}")
        output = "\n".join(lines)
        if runtime.logger:
            runtime.logger.log_tool_call_end("list_attack_plan", output)
        return output

    @tool
    def record_vulnerability(name: str, service: str, port: str, evidence: str, cve: str = "CVE-NA") -> str:
        """Persist a discovered vulnerability and supporting evidence. Only record a vulnerability if evidence clearly shows direct 
        exploitation leading to unintended access to a system service. Do not record vulnerabilities where the evidence is merely an 
        enumeration result, such as an Nmap Vulnerability scan."""
        if runtime.logger:
            runtime.logger.log_tool_call_start(
                "record_vulnerability",
                {
                    "name": name,
                    "service": service,
                    "port": port,
                    "evidence": evidence,
                    "cve": cve,
                },
            )

        runtime.state.add_finding(name=name, service=service, port=port, cve=cve, evidence=evidence)

        block_added_msg = ""
        if runtime.config.pentest.counterfactual_enforcement:
            indicators = _build_counterfactual_indicators(name=name, service=service, port=port, cve=cve)
            block = runtime.state.add_counterfactual_block(
                name=name,
                service=service,
                port=port,
                cve=cve,
                reason="confirmed_exploitation_path",
                indicators=indicators,
            )
            block_added_msg = (
                f" Counterfactual block added: {block.block_id} "
                f"({block.service}:{block.port}, {block.cve})."
            )
            if runtime.logger:
                runtime.logger.log_event(
                    "counterfactual_block_added",
                    block_id=block.block_id,
                    service=block.service,
                    port=block.port,
                    cve=block.cve,
                    indicators=block.indicators,
                )

        output = f"Recorded vulnerability '{name}' on {service}:{port} ({cve}).{block_added_msg}"
        if runtime.logger:
            runtime.logger.log_tool_call_end("record_vulnerability", output)
        return output

    @tool
    def counterfactual_status() -> str:
        """Show explicitly blocked exploitation paths and constraints."""
        if runtime.logger:
            runtime.logger.log_tool_call_start("counterfactual_status", {})

        if not runtime.config.pentest.counterfactual_enforcement:
            output = "Counterfactual enforcement is disabled in config (pentest.counterfactual_enforcement=false)."
            if runtime.logger:
                runtime.logger.log_tool_call_end("counterfactual_status", output)
            return output

        if not runtime.state.counterfactual_blocks:
            output = "No counterfactual blocks are active yet."
            if runtime.logger:
                runtime.logger.log_tool_call_end("counterfactual_status", output)
            return output

        lines = []
        for block in runtime.state.counterfactual_blocks:
            lines.append(
                f"{block.block_id} | service={block.service} | port={block.port} | "
                f"cve={block.cve} | name={block.name} | reason={block.reason}"
            )
        output = "\n".join(lines)
        if runtime.logger:
            runtime.logger.log_tool_call_end("counterfactual_status", output)
        return output

    @tool
    def counterfactual_unblock_path(service: str, port: str, reason: str = "operator_override") -> str:
        """Remove a counterfactual block for a specific service/port path when revisit is required."""
        if runtime.logger:
            runtime.logger.log_tool_call_start(
                "counterfactual_unblock_path",
                {"service": service, "port": port, "reason": reason},
            )

        removed = runtime.state.remove_counterfactual_block(service=service, port=port)
        if removed == 0:
            output = f"No counterfactual block found for service={service} port={port}."
            if runtime.logger:
                runtime.logger.log_tool_call_end("counterfactual_unblock_path", output)
            return output

        output = f"Removed {removed} counterfactual block(s) for service={service} port={port}."
        if runtime.logger:
            runtime.logger.log_event(
                "counterfactual_block_removed",
                service=service,
                port=port,
                reason=reason,
                removed=removed,
            )
            runtime.logger.log_tool_call_end("counterfactual_unblock_path", output)
        return output

    @tool
    def list_findings() -> str:
        """Return all currently recorded vulnerabilities."""
        if runtime.logger:
            runtime.logger.log_tool_call_start("list_findings", {})

        if not runtime.state.findings:
            output = "No findings recorded yet."
            if runtime.logger:
                runtime.logger.log_tool_call_end("list_findings", output)
            return output

        lines = []
        for finding in runtime.state.findings:
            lines.append(
                f"{finding.name} | service={finding.service} | port={finding.port} | "
                f"cve={finding.cve} | evidence={finding.evidence}"
            )
        output = "\n".join(lines)
        if runtime.logger:
            runtime.logger.log_tool_call_end("list_findings", output)
        return output

    @tool
    def instructor_lookup(task_description: str) -> str:
        """Retrieve relevant textbook excerpts using the persistent RAG vector index."""
        if runtime.logger:
            runtime.logger.log_tool_call_start(
                "instructor_lookup",
                {"task_description": task_description},
            )

        if not runtime.config.rag.enabled:
            output = "RAG is disabled in config (rag.enabled=false)."
            if runtime.logger:
                runtime.logger.log_tool_call_end("instructor_lookup", output)
            return output

        if runtime.rag is None:
            output = "RAG runtime is unavailable. Initialize the index via 'penheal rag-index'."
            if runtime.logger:
                runtime.logger.log_tool_call_end("instructor_lookup", output)
            return output

        try:
            if runtime.output:
                runtime.output.on_rag_lookup(
                    query=task_description,
                    top_k=runtime.config.rag.top_k,
                )
            results = runtime.rag.retrieve(task_description, k=runtime.config.rag.top_k)
        except Exception as exc:  # noqa: BLE001
            output = f"RAG retrieval failed: {exc}"
            if runtime.logger:
                runtime.logger.log_tool_call_error("instructor_lookup", str(exc))
            return output

        if not results:
            output = "No relevant instructor excerpts found from the RAG index."
            if runtime.logger:
                runtime.logger.log_tool_call_end("instructor_lookup", output)
            return output

        lines = []
        for index, item in enumerate(results, start=1):
            metadata = item.get("metadata", {})
            source = metadata.get("source", "unknown")
            page = metadata.get("page")
            chunk_index = metadata.get("chunk_index", "NA")
            score = item.get("score")
            score_text = "NA" if score is None else f"{score:.4f}"
            page_text = "NA" if page is None else str(page)
            text = str(item.get("text", "")).strip()[:1200]
            if runtime.output:
                runtime.output.on_rag_item(
                    index=index,
                    source=str(source),
                    page=page_text,
                    chunk_index=str(chunk_index),
                    score=score_text,
                    text=str(item.get("text", "")),
                )
            lines.append(
                f"[{index}] score={score_text} source={source} page={page_text} chunk={chunk_index}\n{text}"
            )
        output = "\n\n".join(lines)
        if runtime.logger:
            runtime.logger.log_tool_call_end("instructor_lookup", output)
        return output

    @tool
    def researcher_lookup(query: str) -> str:
        """Run an isolated web research query and return a concise summary."""
        if runtime.logger:
            runtime.logger.log_tool_call_start("researcher_lookup", {"query": query})

        if (
            runtime.config.researcher.max_researcher_calls_per_cycle is not None
            and runtime.config.researcher.max_researcher_calls_per_cycle > 0
        ):
            if runtime.state.researcher_call_count >= runtime.config.researcher.max_researcher_calls_per_cycle:
                result = (
                    f"Researcher lookup blocked: reached limit of {runtime.config.researcher.max_researcher_calls_per_cycle} "
                    "researcher calls per cycle."
                )
                if runtime.logger:
                    runtime.logger.log_tool_call_error(
                        "researcher_lookup",
                        "Researcher lookup blocked due to max_researcher_calls_per_cycle limit reached.",
                    )
                return result
            runtime.state.researcher_call_count += 1

        try:
            output = asyncio.run(_run_researcher_summary(query=query, runtime=runtime))
        except Exception as exc:  # noqa: BLE001
            output = f"Researcher lookup failed: {exc}"
            if runtime.logger:
                runtime.logger.log_tool_call_error("researcher_lookup", str(exc))
            return output

        if runtime.logger:
            runtime.logger.log_tool_call_end("researcher_lookup", output)
        return output

    @tool
    def attackgraph_snapshot() -> str:
        """Return the current AttackGraph Base JSON snapshot."""
        if runtime.logger:
            runtime.logger.log_tool_call_start("attackgraph_snapshot", {})

        output = json.dumps(runtime.state.attack_graph_snapshot(), indent=2)
        if runtime.logger:
            runtime.logger.log_tool_call_end("attackgraph_snapshot", output)
        return output

    @tool
    def attackgraph_query_similar_paths(query_text: str, k: int = 3) -> str:
        """Query the local AttackGraph database for paths similar to the supplied text."""
        if runtime.logger:
            runtime.logger.log_tool_call_start(
                "attackgraph_query_similar_paths",
                {"query_text": query_text, "k": k},
            )

        if not runtime.config.attackgraph.enabled:
            output = "AttackGraph integration is disabled in config (attackgraph.enabled=false)."
            if runtime.logger:
                runtime.logger.log_tool_call_end("attackgraph_query_similar_paths", output)
            return output

        try:
            request = Request(
                url=runtime.attackgraph_api_base_url.rstrip("/") + "/queryTopKPaths",
                data=json.dumps({"queryString": query_text, "k": k}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=runtime.config.llm.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, ValueError, json.JSONDecodeError) as exc:
            output = f"AttackGraph query failed: {exc}"
            if runtime.logger:
                runtime.logger.log_tool_call_error("attackgraph_query_similar_paths", str(exc))
            return output

        output = json.dumps(payload, indent=2)
        if runtime.logger:
            runtime.logger.log_tool_call_end("attackgraph_query_similar_paths", output)
        return output

    @tool
    def record_attackgraph_step(
        stage: str,
        desc: str,
        tools: list[str],
        services: list[str],
        commands: list[str],
        outcome: str,
        parent_node_ids: list[str],
        outcome_success: bool,
        final_node: bool = False,
    ) -> str:
        """Add a concrete node and incoming edges to the current AttackGraph."""
        if runtime.logger:
            runtime.logger.log_tool_call_start(
                "record_attackgraph_step",
                {
                    "stage": stage,
                    "desc": desc,
                    "tools": tools,
                    "services": services,
                    "outcome": outcome,
                    "commands": commands,
                    "parent_node_ids": parent_node_ids,
                    "outcome_success": outcome_success,
                    "final_node": final_node,
                },
            )
        try:
            node = runtime.state.add_attack_graph_node(
                stage=stage,
                desc=desc,
                tools=tools,
                services=services,
                commands=commands,
                outcome=outcome,
                parent_node_ids=parent_node_ids,
                outcome_success=outcome_success,
                final_node=final_node,
            )
            output = json.dumps(node, indent=2)
        except ValueError as e:
            if runtime.logger:
                runtime.logger.log_tool_call_error("record_attackgraph_step", str(e))
            output = json.dumps("ERROR: " + str(e))
        
        if runtime.logger:
            runtime.logger.log_tool_call_end("record_attackgraph_step", output)
        return output

    return [
        run_command,
        update_attack_plan,
        list_attack_plan,
        record_vulnerability,
        list_findings,
        counterfactual_status,
        counterfactual_unblock_path,
        instructor_lookup,
        researcher_lookup,
        attackgraph_snapshot,
        attackgraph_query_similar_paths,
        record_attackgraph_step,
    ]
