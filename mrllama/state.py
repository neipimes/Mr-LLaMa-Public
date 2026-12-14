from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from langchain_core.messages import BaseMessage
except Exception:  # pragma: no cover - optional dependency shape can vary in tests
    BaseMessage = None  # type: ignore[assignment]


@dataclass
class AttackStep:
    step_id: str
    status: str
    description: str
    result: str
    timestamp: str


@dataclass
class CommandLog:
    command: str
    return_code: int
    stdout: str
    stderr: str
    timestamp: str


@dataclass
class VulnerabilityFinding:
    name: str
    service: str
    port: str
    cve: str
    evidence: str
    timestamp: str


@dataclass
class CounterfactualBlock:
    block_id: str
    name: str
    service: str
    port: str
    cve: str
    reason: str
    indicators: list[str]
    timestamp: str


class PenTestState:
    """Persist runtime artifacts to JSON files for traceability."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.attack_plan_file = self.run_dir / "attack_plan.json"
        self.command_log_file = self.run_dir / "command_log.json"
        self.findings_file = self.run_dir / "findings.json"
        self.counterfactual_file = self.run_dir / "counterfactual_blocks.json"
        self.attack_graph_file = self.run_dir / "attack_graph.json"
        self.summary_file = self.run_dir / "summary.md"
        self.restore_point_file = self.run_dir / "restore_point.json"

        self.graceful_stop_requested: bool = False
        self.restore_cursor: dict[str, Any] | None = None

        self.command_call_count: int = 0
        self.researcher_call_count: int = 0
        self.attack_steps: list[AttackStep] = []
        self.command_logs: list[CommandLog] = []
        self.findings: list[VulnerabilityFinding] = []
        self.counterfactual_blocks: list[CounterfactualBlock] = []
        self.attack_graph: dict[str, Any] = {
            "machineName": "",
            "walkthroughAuthor": "",
            "year": 0,
            "nodes": [],
            "edges": [],
        }
        self._attack_graph_node_counter = 0

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    @classmethod
    def _jsonable(cls, value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, dict):
            return {str(key): cls._jsonable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [cls._jsonable(item) for item in value]
        if BaseMessage is not None and isinstance(value, BaseMessage):
            return {
                "type": getattr(value, "type", value.__class__.__name__),
                "content": cls._jsonable(getattr(value, "content", "")),
            }
        return str(value)

    @staticmethod
    def load_restore_point(restore_point_path: str | Path) -> dict[str, Any]:
        path = Path(restore_point_path)
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, dict):
            raise ValueError("Restore point file must contain a JSON object at the root")
        return payload

    @classmethod
    def from_restore_point(cls, restore_point: dict[str, Any], run_dir: Path) -> "PenTestState":
        state = cls(run_dir=run_dir)
        state_data = restore_point.get("state", {})
        if not isinstance(state_data, dict):
            raise ValueError("restore_point.state must be a JSON object")

        state.attack_steps = [AttackStep(**item) for item in state_data.get("attack_steps", []) or []]
        state.command_logs = [CommandLog(**item) for item in state_data.get("command_logs", []) or []]
        state.findings = [VulnerabilityFinding(**item) for item in state_data.get("findings", []) or []]
        state.counterfactual_blocks = [CounterfactualBlock(**item) for item in state_data.get("counterfactual_blocks", []) or []]

        attack_graph = state_data.get("attack_graph")
        if isinstance(attack_graph, dict):
            state.attack_graph = copy.deepcopy(attack_graph)

        state.graceful_stop_requested = bool(state_data.get("graceful_stop_requested", False))
        state.command_call_count = int(state_data.get("command_call_count", 0))
        state.researcher_call_count = int(state_data.get("researcher_call_count", 0))
        state._attack_graph_node_counter = int(
            state_data.get("attack_graph_node_counter", state._compute_attack_graph_node_counter())
        )

        resume_cursor = state_data.get("restore_cursor") or restore_point.get("resume")
        if isinstance(resume_cursor, dict):
            state.restore_cursor = copy.deepcopy(resume_cursor)

        return state

    def set_restore_cursor(
        self,
        *,
        node: str,
        cycle: int,
        input_text: str,
        step_state: dict[str, Any] | None = None,
    ) -> None:
        self.restore_cursor = {
            "node": node,
            "cycle": cycle,
            "input": input_text,
            "step_state": self._jsonable(copy.deepcopy(step_state)) if step_state is not None else None,
        }

    def _restore_cursor_payload(self) -> dict[str, Any]:
        if self.restore_cursor is not None:
            return self._jsonable(copy.deepcopy(self.restore_cursor))
        return {
            "node": "planner",
            "cycle": 0,
            "input": "",
            "step_state": None,
        }

    def write_restore_point(
        self,
        *,
        reason: str,
        strategy: str,
        target_ip: str,
        config: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        restore_point = {
            "schema_version": 1,
            "created_at": self._now(),
            "reason": reason,
            "strategy": strategy,
            "target_ip": target_ip,
            "run_dir": str(self.run_dir),
            "config": copy.deepcopy(config),
            "resume": self._restore_cursor_payload(),
            "state": self.snapshot(),
        }
        if extra:
            restore_point.update(extra)

        self.restore_point_file.write_text(
            json.dumps(restore_point, indent=2),
            encoding="utf-8",
        )
        return restore_point

    def add_attack_step(self, step_id: str, status: str, description: str, result: str = "") -> AttackStep:
        step = AttackStep(
            step_id=step_id,
            status=status,
            description=description,
            result=result,
            timestamp=self._now(),
        )
        self.attack_steps.append(step)
        self._flush_attack_steps()
        return step

    def add_command_log(self, command: str, return_code: int, stdout: str, stderr: str) -> CommandLog:
        log = CommandLog(
            command=command,
            return_code=return_code,
            stdout=stdout,
            stderr=stderr,
            timestamp=self._now(),
        )
        self.command_logs.append(log)
        self._flush_command_logs()
        return log

    def add_finding(self, name: str, service: str, port: str, cve: str, evidence: str) -> VulnerabilityFinding:
        finding = VulnerabilityFinding(
            name=name,
            service=service,
            port=port,
            cve=cve,
            evidence=evidence,
            timestamp=self._now(),
        )
        self.findings.append(finding)
        self._flush_findings()
        return finding

    def add_counterfactual_block(
        self,
        *,
        name: str,
        service: str,
        port: str,
        cve: str,
        reason: str,
        indicators: list[str],
    ) -> CounterfactualBlock:
        block = CounterfactualBlock(
            block_id=f"block-{len(self.counterfactual_blocks) + 1}",
            name=name,
            service=service,
            port=port,
            cve=cve,
            reason=reason,
            indicators=indicators,
            timestamp=self._now(),
        )
        self.counterfactual_blocks.append(block)
        self._flush_counterfactual_blocks()
        return block

    def initialize_attack_graph(self, base_json: dict[str, Any] | None = None) -> dict[str, Any]:
        graph = copy.deepcopy(base_json) if base_json is not None else {
            "machineName": "",
            "walkthroughAuthor": "",
            "year": 0,
            "nodes": [],
            "edges": [],
        }
        graph.setdefault("machineName", "")
        graph.setdefault("walkthroughAuthor", "")
        graph.setdefault("year", 0)
        graph.setdefault("nodes", [])
        graph.setdefault("edges", [])
        self.attack_graph = graph
        self._attack_graph_node_counter = self._compute_attack_graph_node_counter()
        self._flush_attack_graph()
        return self.attack_graph

    def attack_graph_snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self.attack_graph)

    def add_attack_graph_node(
        self,
        *,
        stage: str,
        desc: str,
        tools: list[str],
        services: list[str],
        commands: list[str],
        outcome: str,
        parent_node_ids: list[str],
        outcome_success: bool,
        final_node: bool = False,
    ) -> dict[str, Any]:
        if not self.attack_graph.get("nodes") and not self.attack_graph.get("edges"):
            self.initialize_attack_graph(self.attack_graph)

        node_id = self._next_attack_graph_node_id()
        node = {
            "nodeID": node_id,
            "stage": stage,
            "desc": desc,
            "tools": tools,
            "services": services,
            "commands": commands,
            "outcome": outcome,
            "finalNode": final_node,
            "outcomeSuccess": outcome_success,
        }

        nodes = self.attack_graph.setdefault("nodes", [])
        edges = self.attack_graph.setdefault("edges", [])

        if nodes: # Nodes already exist.
            nodes.append(node)
            for parent_node_id in parent_node_ids:
                if parent_node_id in nodes:
                    if nodes[parent_node_id].finalNode:
                        raise ValueError("Parent node " + parent_node_id + " is labelled as a final node.")
                    edges.append([str(parent_node_id), node_id])
                else: # Parent node does not exist
                    raise ValueError("Parent node does not exist.")
        else: # No nodes, first node in graph.
            nodes.append(node)

        self._flush_attack_graph()
        return node

    def _compute_attack_graph_node_counter(self) -> int:
        max_node = 0
        for node in self.attack_graph.get("nodes", []):
            node_id = str(node.get("nodeID", ""))
            digits = "".join(character for character in node_id if character.isdigit())
            if digits:
                max_node = max(max_node, int(digits))
        return max_node

    def _next_attack_graph_node_id(self) -> str:
        self._attack_graph_node_counter += 1
        return f"ag-{self._attack_graph_node_counter}"

    def _flush_attack_graph(self) -> None:
        self.attack_graph_file.write_text(
            json.dumps(self.attack_graph, indent=2),
            encoding="utf-8",
        )

    def remove_counterfactual_block(self, *, service: str, port: str) -> int:
        before = len(self.counterfactual_blocks)
        service_lc = service.strip().lower()
        port_lc = port.strip().lower()
        self.counterfactual_blocks = [
            block
            for block in self.counterfactual_blocks
            if not (block.service.strip().lower() == service_lc and block.port.strip().lower() == port_lc)
        ]
        removed = before - len(self.counterfactual_blocks)
        if removed:
            self._flush_counterfactual_blocks()
        return removed

    def write_summary(self, content: str) -> None:
        self.summary_file.write_text(content, encoding="utf-8")

    def snapshot(self) -> dict:
        return {
            "attack_steps": [asdict(step) for step in self.attack_steps],
            "command_logs": [asdict(log) for log in self.command_logs],
            "findings": [asdict(finding) for finding in self.findings],
            "counterfactual_blocks": [asdict(block) for block in self.counterfactual_blocks],
            "attack_graph": self.attack_graph_snapshot(),
            "run_dir": str(self.run_dir),
            "command_call_count": self.command_call_count,
            "researcher_call_count": self.researcher_call_count,
            "graceful_stop_requested": self.graceful_stop_requested,
            "attack_graph_node_counter": self._attack_graph_node_counter,
            "restore_cursor": self._jsonable(copy.deepcopy(self.restore_cursor)),
        }

    def _flush_attack_steps(self) -> None:
        self.attack_plan_file.write_text(
            json.dumps([asdict(step) for step in self.attack_steps], indent=2),
            encoding="utf-8",
        )

    def _flush_command_logs(self) -> None:
        self.command_log_file.write_text(
            json.dumps([asdict(log) for log in self.command_logs], indent=2),
            encoding="utf-8",
        )

    def _flush_findings(self) -> None:
        self.findings_file.write_text(
            json.dumps([asdict(finding) for finding in self.findings], indent=2),
            encoding="utf-8",
        )

    def _flush_counterfactual_blocks(self) -> None:
        self.counterfactual_file.write_text(
            json.dumps([asdict(block) for block in self.counterfactual_blocks], indent=2),
            encoding="utf-8",
        )


PenHealState = PenTestState
