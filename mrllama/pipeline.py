from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .agents import build_penheal_agent
from .config import PenHealConfig
from .models import build_chat_model
from .run_naming import build_run_dir, normalize_run_name
from .rag import PenHealRAG
from .runtime_output import RuntimeOutput
from .run_logging import PenHealCallbackHandler, RunLogger
from .state import PenTestState
from .tools import ToolRuntime, build_tools, sync_researcher_environment
from .coordination import get_strategy

import sys
import threading

_STOP_COMMANDS = {"stop", "exit", "quit", "end", "halt", "abort"}


class RunRestorePointError(RuntimeError):
    def __init__(self, message: str, *, restore_file: str) -> None:
        super().__init__(message)
        self.restore_file = restore_file

def _start_graceful_stop_listener(state, run_logger, runtime_output):
    if not sys.stdin or not sys.stdin.isatty():
        return None  # non-interactive: nothing to listen on
    def _listen():
        try:
            for line in sys.stdin:
                token = line.strip().lower()
                if token in _STOP_COMMANDS:
                    state.graceful_stop_requested = True
                    run_logger.log_event("graceful_stop_requested", command=token)
                    if runtime_output:
                        runtime_output.on_coordination(
                            "Graceful stop requested by operator. Planner will end the test."
                        )
                    break
        except Exception:
            pass
    thread = threading.Thread(target=_listen, daemon=True, name="graceful-stop-listener")
    thread.start()
    return thread

def _extract_final_text(result: dict[str, Any]) -> str:
    messages = result.get("messages", [])
    for message in reversed(messages):
        content = message.content if hasattr(message, "content") else None
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            text_blocks = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_blocks.append(block.get("text", ""))
            merged = "\n".join(block for block in text_blocks if block.strip())
            if merged.strip():
                return merged
    return "No textual final response returned by the agent."


def run_penheal(
    config: PenHealConfig,
    target_ip: str | None,
    restore_point: dict[str, Any] | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    effective_run_name = run_name if run_name is not None else (restore_point.get("run_name") if restore_point else None)
    run_name = normalize_run_name(effective_run_name)
    run_dir = build_run_dir(config.runtime.runs_dir, timestamp, run_name)
    runtime_output = None if config.runtime.debug_verbose else RuntimeOutput()

    if restore_point is not None:
        state = PenTestState.from_restore_point(restore_point, run_dir=run_dir)
        target_ip = target_ip or str(restore_point.get("target_ip", "")).strip() or None
    else:
        state = PenTestState(run_dir=run_dir)

    if target_ip is None:
        raise ValueError("target_ip is required to start or resume a PenHeal run")

    run_logger = RunLogger(
        run_dir=run_dir,
        filename_prefix="events",
        level=config.runtime.log_level,
        echo_to_console=config.runtime.debug_verbose,
    )
    callback_handler = PenHealCallbackHandler(run_logger=run_logger)

    run_logger.log_event(
        "run_start",
        target_ip=target_ip,
        run_name=run_name,
        run_dir=str(run_dir),
        max_steps=config.pentest.max_steps,
        rag_enabled=config.rag.enabled,
    )
    if restore_point is not None:
        run_logger.log_event(
            "run_resume",
            restore_file=str(restore_point.get("source_file", restore_point.get("run_dir", "unknown"))),
            resume=restore_point.get("resume", {}),
            source_run_dir=restore_point.get("run_dir"),
            source_run_name=restore_point.get("run_name"),
            run_name=run_name,
        )
    if runtime_output:
        runtime_output.on_run_start(target_ip=target_ip, max_steps=config.pentest.max_steps)

    rag: PenHealRAG | None = None
    rag_status: dict[str, Any] = {"enabled": False, "status": "disabled"}
    if config.rag.enabled:
        rag = PenHealRAG(config=config, working_dir=Path.cwd(), logger=run_logger)
        rag_status = rag.ensure_index(force_rebuild=config.rag.force_rebuild)
        run_logger.log_event("rag_index_status", rag_status=rag_status)

    runtime = ToolRuntime(
        config=config,
        state=state,
        working_dir=Path.cwd(),
        rag=rag,
        rag_status=rag_status,
        logger=run_logger,
        output=runtime_output,
    )
    sync_researcher_environment(config)
    tools = build_tools(runtime)
    # Select coordination strategy and delegate orchestration
    if config.coordination is None or not getattr(config.coordination, "strategy", None):
        run_logger.log_event("strategy_missing")
        raise ValueError(
            "coordination configuration missing: set coordination.strategy to a supported strategy (e.g., 'mrllama', 'deepagents', or 'penheal')"
        )

    strategy_name = config.coordination.strategy
    if restore_point is not None and restore_point.get("strategy") and restore_point.get("strategy") != strategy_name:
        raise ValueError(
            f"Restore point strategy '{restore_point.get('strategy')}' does not match selected strategy '{strategy_name}'"
        )
    run_logger.log_event("strategy_selected", strategy=strategy_name)
    strategy = get_strategy(strategy_name)
    
    # Each agent for a particular strategy requires a separate model object to retain agent-local conversation data.
    modelNames = strategy.agentNames
    modelDict: dict[str, Any] = {}
    for name in modelNames:
        modelDict[name] = build_chat_model(config.llm, callbacks=[callback_handler])

    if config.coordination.graceful_stop_enabled:
        listener = _start_graceful_stop_listener(state, run_logger, runtime_output)
        if runtime_output:
            runtime_output.on_coordination(
                "Type 'stop' (Enter) at any time to request a graceful end to the test."
            )

    restore_metadata: dict[str, Any] | None = None
    try:
        result = strategy.run(
            model=modelDict,
            tools=tools,
            config=config,
            runtime=runtime,
            state=state,
            run_logger=run_logger,
            runtime_output=runtime_output,
            target_ip=target_ip,
        )
    except KeyboardInterrupt as exc:
        restore_metadata = state.write_restore_point(
            reason="keyboard_interrupt",
            strategy=strategy_name,
            target_ip=target_ip,
            config=config.model_dump(mode="json"),
            extra={"error": str(exc), "run_name": run_name},
        )
        run_logger.log_event("restore_point_written", restore_file=str(state.restore_point_file), reason="keyboard_interrupt")
        raise RunRestorePointError("PenHeal run interrupted by user", restore_file=str(state.restore_point_file)) from exc
    except Exception as exc:  # noqa: BLE001
        run_logger.log_event("strategy_invoke_error", strategy=strategy_name, error=str(exc))
        restore_metadata = state.write_restore_point(
            reason="exception",
            strategy=strategy_name,
            target_ip=target_ip,
            config=config.model_dump(mode="json"),
            extra={"error": str(exc), "run_name": run_name},
        )
        run_logger.log_event("restore_point_written", restore_file=str(state.restore_point_file), reason="exception")
        raise RunRestorePointError(str(exc), restore_file=str(state.restore_point_file)) from exc

    if state.graceful_stop_requested:
        restore_metadata = state.write_restore_point(
            reason="graceful_stop",
            strategy=strategy_name,
            target_ip=target_ip,
            config=config.model_dump(mode="json"),
            extra={"run_name": run_name},
        )
        run_logger.log_event("restore_point_written", restore_file=str(state.restore_point_file), reason="graceful_stop")

    final_summary = _extract_final_text(result)
    run_logger.log_event("agent_output", final_summary=final_summary, raw_result=result)
    if runtime_output:
        runtime_output.on_coordination("Agent execution complete. Writing summary artifacts.")
    state.write_summary(final_summary)
    run_logger.log_event(
        "run_complete",
        findings_count=len(state.findings),
        command_count=len(state.command_logs),
        graceful_stop_requested=state.graceful_stop_requested,
    )

    return {
        "run_name": run_name,
        "run_dir": str(run_dir),
        "log_file": str(run_logger.log_path),
        "agent_summary": final_summary,
        "snapshot": state.snapshot(),
        "rag_status": rag_status,
        "restore_file": str(state.restore_point_file) if state.restore_point_file.exists() else None,
        "status": "stopped" if state.graceful_stop_requested else "completed",
        "restore_metadata": restore_metadata,
    }


def build_rag_index(config: PenHealConfig, force_rebuild: bool = False) -> dict[str, Any]:
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(config.runtime.runs_dir).resolve() / f"rag_index_{timestamp}"
    run_logger = RunLogger(run_dir=run_dir, filename_prefix="rag_index", level=config.runtime.log_level)

    run_logger.log_event("rag_index_start", run_dir=str(run_dir), force_rebuild=force_rebuild)
    rag = PenHealRAG(config=config, working_dir=Path.cwd(), logger=run_logger)
    status = rag.ensure_index(force_rebuild=force_rebuild)
    run_logger.log_event("rag_index_complete", status=status)

    status["run_dir"] = str(run_dir)
    status["log_file"] = str(run_logger.log_path)
    return status
