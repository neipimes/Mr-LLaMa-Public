from __future__ import annotations

import argparse
import json
from typing import Any

from .config import PenHealConfig, load_config
from .pipeline import RunRestorePointError, build_rag_index, run_penheal
from .state import PenTestState


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="penheal",
        description="PenHeal exploitation-only framework implemented with DeepAgents.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run exploitation workflow")
    run_parser.add_argument("--target", default=None, help="Target host IP address")
    run_parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML config file",
    )
    run_parser.add_argument("--llm-base-url", default=None, help="OpenAI-compatible server base URL")
    run_parser.add_argument("--llm-host", default=None, help="LLM server host/IP, e.g. 127.0.0.1")
    run_parser.add_argument("--llm-port", type=int, default=1234, help="LLM server port")
    run_parser.add_argument("--llm-model", default=None, help="Model name served by the local LLM server")
    run_parser.add_argument("--embedding-model", default=None, help="Embedding model served by LM Studio")
    run_parser.add_argument("--embedding-base-url", default=None, help="Embedding endpoint base URL")
    run_parser.add_argument("--max-steps", type=int, default=None, help="Override pentest.max_steps")
    run_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose JSON runtime logging in the console",
    )
    run_parser.add_argument(
        "--coordination-strategy",
        default=None,
        help="Override coordination strategy from config (e.g., 'deepagents', 'penheal', or 'mrllama')",
    )
    run_parser.add_argument(
        "--planner-prompt-file",
        default=None,
        help="Path to a .txt file whose contents are appended to the Planner/Main coordinator system prompt.",
    )
    run_parser.add_argument(
        "--no-graceful-stop",
        action="store_true",
        help="Disable the interactive graceful-stop listener.",
    )
    run_parser.add_argument(
        "--restore-from",
        default=None,
        help="Path to a restore_point.json file to resume from.",
    )
    run_parser.add_argument(
        "--run-name",
        default=None,
        help="Optional identifier prefix for run data and the run directory name.",
    )
    run_parser.add_argument(
        "--run-tag",
        default="",
        help="Optional tag to append to the run directory name for easier identification.",
    )

    resume_parser = subparsers.add_parser("resume", help="Resume from a restore point")
    resume_parser.add_argument(
        "--restore-file",
        required=True,
        help="Path to a restore_point.json file to resume from.",
    )
    resume_parser.add_argument("--target", default=None, help="Override the restored target host IP address")
    resume_parser.add_argument(
        "--config",
        default=None,
        help="Optional path to a YAML config file to override the config embedded in the restore point",
    )
    resume_parser.add_argument("--llm-base-url", default=None, help="OpenAI-compatible server base URL")
    resume_parser.add_argument("--llm-host", default=None, help="LLM server host/IP, e.g. 127.0.0.1")
    resume_parser.add_argument("--llm-port", type=int, default=1234, help="LLM server port")
    resume_parser.add_argument("--llm-model", default=None, help="Model name served by the local LLM server")
    resume_parser.add_argument("--embedding-model", default=None, help="Embedding model served by LM Studio")
    resume_parser.add_argument("--embedding-base-url", default=None, help="Embedding endpoint base URL")
    resume_parser.add_argument("--max-steps", type=int, default=None, help="Override pentest.max_steps")
    resume_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose JSON runtime logging in the console",
    )
    resume_parser.add_argument(
        "--coordination-strategy",
        default=None,
        help="Override coordination strategy from config (e.g., 'deepagents', 'penheal', or 'mrllama')",
    )
    resume_parser.add_argument(
        "--planner-prompt-file",
        default=None,
        help="Path to a .txt file whose contents are appended to the Planner/Main coordinator system prompt.",
    )
    resume_parser.add_argument(
        "--no-graceful-stop",
        action="store_true",
        help="Disable the interactive graceful-stop listener.",
    )
    resume_parser.add_argument(
        "--run-name",
        default=None,
        help="Optional identifier prefix for resumed run data and the run directory name.",
    )

    index_parser = subparsers.add_parser("rag-index", help="Build or refresh the local RAG vector index")
    index_parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML config file",
    )
    index_parser.add_argument("--llm-base-url", default=None, help="OpenAI-compatible server base URL")
    index_parser.add_argument("--llm-host", default=None, help="LLM server host/IP, e.g. 127.0.0.1")
    index_parser.add_argument("--llm-port", type=int, default=1234, help="LLM server port")
    index_parser.add_argument("--embedding-model", default=None, help="Embedding model served by LM Studio")
    index_parser.add_argument("--embedding-base-url", default=None, help="Embedding endpoint base URL")
    index_parser.add_argument("--force-rebuild", action="store_true", help="Rebuild the vector index from scratch")

    return parser


def _load_restore_point(restore_file: str) -> dict[str, Any]:
    restore_point = PenTestState.load_restore_point(restore_file)
    restore_point["source_file"] = restore_file
    return restore_point


def _resolve_base_url(args: argparse.Namespace) -> str | None:
    if args.llm_base_url:
        return args.llm_base_url

    if args.llm_host:
        return f"http://{args.llm_host}:{args.llm_port}/v1"

    host = input("LM Studio/OpenAI server host (blank to keep config): ").strip()
    if not host:
        return None

    port_raw = input(f"Server port [{args.llm_port}]: ").strip()
    port = int(port_raw) if port_raw else args.llm_port
    return f"http://{host}:{port}/v1"


def _collect_overrides(args: argparse.Namespace, *, prompt_for_base_url: bool) -> dict[str, Any]:
    overrides: dict[str, Any] = {}

    if args.llm_base_url or args.llm_host or prompt_for_base_url:
        base_url = _resolve_base_url(args) if (args.llm_base_url or args.llm_host or prompt_for_base_url) else None
        if base_url:
            overrides.setdefault("llm", {})["base_url"] = base_url

    llm_model = getattr(args, "llm_model", None)
    if llm_model:
        overrides.setdefault("llm", {})["model"] = llm_model

    embedding_model = getattr(args, "embedding_model", None)
    if embedding_model:
        overrides.setdefault("llm", {})["embedding_model"] = embedding_model

    embedding_base_url = getattr(args, "embedding_base_url", None)
    if embedding_base_url:
        overrides.setdefault("llm", {})["embedding_base_url"] = embedding_base_url

    max_steps = getattr(args, "max_steps", None)
    if max_steps is not None:
        overrides.setdefault("pentest", {})["max_steps"] = max_steps

    if getattr(args, "debug", False):
        overrides.setdefault("runtime", {})["debug_verbose"] = True

    planner_prompt_file = getattr(args, "planner_prompt_file", None)
    if planner_prompt_file:
        overrides.setdefault("coordination", {})["additional_planner_prompt_file"] = planner_prompt_file

    if getattr(args, "no_graceful_stop", False):
        overrides.setdefault("coordination", {})["graceful_stop_enabled"] = False

    return overrides


def _build_config(
    args: argparse.Namespace,
    restore_point: dict[str, Any] | None,
    overrides: dict[str, Any],
) -> PenHealConfig:
    config_path = getattr(args, "config", None)
    if restore_point is not None and config_path is None:
        return load_config(config_data=restore_point["config"], overrides=overrides)

    if config_path is None:
        config_path = "config/default.yaml"

    return load_config(config_path=config_path, overrides=overrides)


def _resolve_target_ip(args: argparse.Namespace, restore_point: dict[str, Any] | None) -> str:
    target_ip = getattr(args, "target", None)
    restored_target = str(restore_point.get("target_ip", "")).strip() if restore_point else ""

    if target_ip and restored_target and target_ip != restored_target:
        raise ValueError(
            f"Target IP '{target_ip}' does not match restore point target '{restored_target}'"
        )

    if target_ip:
        return target_ip
    if restored_target:
        return restored_target

    raise ValueError("A target IP is required for this run")


def _resolve_run_name(args: argparse.Namespace, restore_point: dict[str, Any] | None) -> str | None:
    run_name = getattr(args, "run_name", None)
    if run_name is None and restore_point is not None:
        run_name = restore_point.get("run_name")

    return run_name if isinstance(run_name, str) or run_name is None else None


def _execute_run(args: argparse.Namespace, *, restore_point: dict[str, Any] | None, prompt_for_base_url: bool) -> int:
    overrides = _collect_overrides(args, prompt_for_base_url=prompt_for_base_url)
    config = _build_config(args, restore_point, overrides)
    target_ip = _resolve_target_ip(args, restore_point)
    run_name = _resolve_run_name(args, restore_point)

    try:
        if getattr(args, "coordination_strategy", None):
            config = load_config(
                config_data=config.model_dump(mode="json"),
                overrides={"coordination": {"strategy": args.coordination_strategy}},
            )
        result = run_penheal(
            config=config,
            target_ip=target_ip,
            restore_point=restore_point,
            run_name=run_name,
        )
    except RunRestorePointError as exc:
        print(f"PenHeal run failed: {exc}")
        print(f"Restore point saved to: {exc.restore_file}")
        raise SystemExit(1) from exc
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        print(f"PenHeal run failed: {msg}")
        if "coordination configuration missing" in msg or "coordination.strategy" in msg:
            print(
                "\nHint: coordination.strategy is required.\n"
                "Set it in your config YAML under the `coordination` key, for example:\n\n"
                "coordination:\n"
                "  strategy: \"mrllama\"\n\n"
                "Or pass it on the CLI with: --coordination-strategy mrllama\n"
                "Supported strategies: 'deepagents', 'penheal', 'mrllama'."
            )
        raise SystemExit(1) from exc

    print("\n=== PenHeal Run Complete ===")
    if result.get("run_name"):
        print(f"Run name: {result['run_name']}")
    print(f"Run directory: {result['run_dir']}")
    print(f"Structured log: {result.get('log_file', 'N/A')}")
    if result.get("restore_file"):
        print(f"Restore point: {result['restore_file']}")
    if result.get("status") == "stopped":
        print("Run ended early because a graceful stop was requested.")
    if config.runtime.debug_verbose:
        print("\n--- RAG Status ---")
        print(json.dumps(result.get("rag_status", {}), indent=2))
    else:
        rag_status = result.get("rag_status", {})
        print(
            "RAG: "
            f"status={rag_status.get('status', 'unknown')} "
            f"enabled={rag_status.get('enabled', False)} "
            f"rebuilt={rag_status.get('rebuilt', False)}"
        )
    print("\n--- Agent Summary ---")
    print(result["agent_summary"])
    findings = result["snapshot"]["findings"]
    commands = result["snapshot"].get("command_logs", [])

    print("\n--- Findings ---")
    print(f"Count: {len(findings)}")
    print(f"Commands executed: {len(commands)}")
    print("JSON of findings: ")
    print(json.dumps(findings, indent=2))
    return 0


def _execute_rag_index(args: argparse.Namespace) -> int:
    overrides = _collect_overrides(args, prompt_for_base_url=False)
    config = _build_config(args, None, overrides)

    try:
        status = build_rag_index(config=config, force_rebuild=args.force_rebuild)
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        print(f"RAG indexing failed: {msg}")
        if "coordination configuration missing" in msg or "coordination.strategy" in msg:
            print(
                "\nHint: coordination.strategy is required.\n"
                "Set it in your config YAML under the `coordination` key, for example:\n\n"
                "coordination:\n"
                "  strategy: \"mrllama\"\n\n"
                "Or pass it on the CLI with: --coordination-strategy mrllama\n"
                "Supported strategies: 'deepagents', 'penheal', 'mrllama'."
            )
        raise SystemExit(1) from exc

    print("\n=== PenHeal RAG Index ===")
    print(json.dumps(status, indent=2))
    print(f"Log file: {status.get('log_file', 'N/A')}")
    return 0


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "run":
        restore_point = _load_restore_point(args.restore_from) if getattr(args, "restore_from", None) else None
        raise SystemExit(_execute_run(args, restore_point=restore_point, prompt_for_base_url=restore_point is None))

    if args.command == "resume":
        restore_point = _load_restore_point(args.restore_file)
        raise SystemExit(_execute_run(args, restore_point=restore_point, prompt_for_base_url=False))

    if args.command == "rag-index":
        raise SystemExit(_execute_rag_index(args))


if __name__ == "__main__":
    main()
