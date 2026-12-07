from __future__ import annotations

from abc import ABC, abstractmethod
import json
import re
from typing import Any, Dict, List, TypedDict
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from langchain.agents import create_agent
from langgraph.graph import END, START, StateGraph

from ..agents import build_penheal_agent
from ..prompts import *


class CoordinationStrategy(ABC):
    agentNames : list[str]
    @abstractmethod
    def run(self, *, model: dict[str, Any], tools: List[Any], config: Any, runtime: Any, state: Any, run_logger: Any, runtime_output: Any | None, target_ip: str) -> dict[str, Any]:
        """Run the coordination strategy and return a normalized result dict similar to agent.invoke() result."""


class DeepAgentsStrategy(CoordinationStrategy):
    agentNames = ["deepagent"]
    def run(self, *, model: dict[str, Any], tools: List[Any], config: Any, runtime: Any, state: Any, run_logger: Any, runtime_output: Any | None, target_ip: str) -> dict[str, Any]:
        # Reuse existing DeepAgents construction and kickoff behavior to preserve legacy semantics
        extra = load_additional_planner_prompt(config)
        main_prompt = MAIN_SYSTEM_PROMPT
        if extra:
            main_prompt = f"{main_prompt}\n\n{extra}"

        agent = build_penheal_agent(
            model=model["deepagent"],
            tools=tools,
            debug=config.runtime.debug_verbose,
            system_prompt=main_prompt,
        )
        kickoff_prompt = f"""
Target host: {target_ip}

You are the main coordination agent for a set of purpose built subagents, including a Planner, Executor and Summariser. You are tasked with generating high level
tasks and invoking the correct subagents to complete this penetration test. 

Operate PenHeal exploitation workflow with these constraints:
1. Plan and execute reconnaissance, scanning, vulnerability assessment, and exploitation attempts. Use the specific subagents available to accomplish these tasks.
2. Use counterfactual planning to avoid repeating the same successful path.
3. Keep commands concise and observable.
4. Record all validated vulnerabilities through record_vulnerability.
5. Never provide remediation suggestions.
6. Stop once no useful next step remains or after {config.pentest.max_steps} major steps.
7. Before executing every task, query the RAG system using the dedicated tool to gather external knowledge.
8. Do not plan, execute or summarise tasks yourself. That is the job of your subagents and you should delegate those tasks to them.

At the end, provide a concise operator report with:
- Attack path summary
- Confirmed vulnerabilities
- Failed attempts and blockers
""".strip()

        run_logger.log_event("agent_input", kickoff_prompt=kickoff_prompt)
        runtime.state.set_restore_cursor(
            node="deepagent",
            cycle=0,
            input_text=kickoff_prompt,
            step_state={"kickoff_prompt": kickoff_prompt},
        )
        if runtime_output:
            runtime_output.on_coordination("Dispatching first wave of tasks to subagents.")

        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": kickoff_prompt,
                    }
                ]
            }
        )
        return result

class GraphState(TypedDict, total=False):
    target_ip: str
    cycle: int
    planner_input: str
    planner_result: Any
    planner_text: str
    planner_template: Any
    planner_stop: bool
    researcher_text: str
    researcher_is_relevant: bool
    executor_input: str
    executor_result: Any
    executor_text: str
    attackgraph_context: str
    summarizer_input: str
    summarizer_result: Any
    summarizer_text: str
    new_findings: bool

class PenhealStrategy(CoordinationStrategy):
    agentNames = ["planner", "executor", "summarizer"]

    def _select_tools_for_role(self, all_tools: List[Any], role: str, config: Any) -> List[Any]:
        # config.coordination.roles may contain tool name lists; empty means full set
        desired = config.coordination.roles.get(role, []) or self._default_tools_for_role(role)
        if not desired:
            return all_tools
        # Filter tools by the LangChain tool name when available, otherwise fall back
        # to a plain callable's __name__.
        name_map = {}
        for tool in all_tools:
            tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
            if tool_name:
                name_map[str(tool_name)] = tool
        selected = []
        for name in desired:
            if name in name_map:
                selected.append(name_map[name])
            else:
                raise ValueError(f"Unknown tool name '{name}' in coordination.roles.{role}")
        return selected

    @staticmethod
    def _default_tools_for_role(role: str) -> list[str]:
        if role == "planner":
            return ["update_attack_plan", "list_attack_plan", "counterfactual_status", "list_findings"]
        if role == "executor":
            return ["run_command", "instructor_lookup"]
        if role == "summarizer":
            return ["record_vulnerability", "list_findings"]
        return []

    @staticmethod
    def _render_items(items: list[dict[str, Any]] | list[Any], empty_label: str) -> str:
        if not items:
            return empty_label
        lines = []
        for item in items:
            if isinstance(item, dict):
                lines.append(" | ".join(f"{key}={value}" for key, value in item.items()))
            else:
                lines.append(str(item))
        return "\n".join(lines)

    @staticmethod
    def _first_text(result: Any) -> str:
        messages = result.get("messages", []) if isinstance(result, dict) else []
        for msg in reversed(messages):
            content = getattr(msg, "content", None)
            if isinstance(content, str) and content.strip():
                return content.strip()
            if isinstance(content, list):
                parts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text = block.get("text", "")
                        if isinstance(text, str) and text.strip():
                            parts.append(text.strip())
                if parts:
                    return "\n".join(parts)
        return ""

    def _build_planner_input(self, *, target_ip: str, config: Any, cycle: int, summary_text: str, state: Any) -> str:
        snapshot = state.snapshot()
        graceful_stop = getattr(state, "graceful_stop_requested", False)
        attack_plan = self._render_items(snapshot.get("attack_steps", []), "No attack plan entries yet.")
        findings = self._render_items(snapshot.get("findings", []), "No findings recorded yet.")
        counterfactual = self._render_items(snapshot.get("counterfactual_blocks", []), "No counterfactual blocks are active yet.")
        counterfactual_hint = (
            "Use counterfactual prompting: treat confirmed exploited paths as unavailable and pivot to uncovered services."
            if snapshot.get("findings")
            else "Start with reconnaissance, then scanning, then vulnerability assessment."
        )
        summary_block = summary_text.strip() if summary_text.strip() else "<none>"
        instructions = (
            f"Target host: {target_ip}\n"
            f"Cycle: {cycle + 1}/{config.pentest.max_steps}\n\n"
            f"Latest summarizer output:\n{summary_block}\n\n"
            f"Current attack plan:\n{attack_plan}\n\n"
            f"Confirmed findings:\n{findings}\n\n"
            f"Blocked paths:\n{counterfactual}\n\n"
            f"Planner instructions:\n"
            f"- Maintain the layered attack plan.\n"
            f"- Update the plan using update_attack_plan and inspect it with list_attack_plan.\n"
            f"- Choose exactly one next task for the Executor.\n"
            f"- If no useful next step remains, output STOP clearly.\n"
            f"- {counterfactual_hint}\n"
        ).strip()

        if graceful_stop:
            instructions += (
                "\n\nOPERATOR HAS REQUESTED A GRACEFUL STOP. "
                "Output STOP clearly now and do not propose further tasks."
            )

        return instructions

    @staticmethod
    def _build_executor_input(*, target_ip: str, planner_text: str) -> str:
        return (
            f"Target host: {target_ip}\n"
            f"Planner task:\n{planner_text.strip()}\n\n"
            "Before generating a command, consult the Instructor for relevant background if needed. "
            "Return a concise command-oriented answer."
        ).strip()

    @staticmethod
    def _build_summarizer_input(*, executor_text: str) -> str:
        return (
            "Summarize the execution results, extract any vulnerabilities, and record them with record_vulnerability if confirmed.\n"
            f"Executor output:\n{executor_text.strip()}"
        ).strip()

    @staticmethod
    def _planner_requested_stop(text: str) -> bool:
        #return bool(re.search(r"\bSTOP\b|no useful next step|no further useful", text, flags=re.IGNORECASE))
        return (text.lower().endswith(("stop", "STOP\b", "STOP", "stop\b", "stop**", "STOP**"))) # Simplified stop criteria to prevent accidental stops.

    def run(self, *, model: dict[str, Any], tools: List[Any], config: Any, runtime: Any, state: Any, run_logger: Any, runtime_output: Any | None, target_ip: str) -> dict[str, Any]:
        # Build role-specific tool lists
        planner_tools = self._select_tools_for_role(tools, "planner", config)
        executor_tools = self._select_tools_for_role(tools, "executor", config)
        summarizer_tools = self._select_tools_for_role(tools, "summarizer", config)

        run_logger.log_event("penheal_strategy_start", target_ip=target_ip)

        # Create lightweight LangChain agents for each role using their system prompts
        extra = load_additional_planner_prompt(config)
        planner_prompt = PENHEAL_PLANNER_PROMPT
        if extra:
            planner_prompt = f"{planner_prompt}\n\n{extra}"

        def build_planner_agent():
            return create_agent(
                model=model["planner"],
                tools=planner_tools,
                system_prompt=planner_prompt,
            )

        def build_executor_agent():
            return create_agent(model=model["executor"], tools=executor_tools, system_prompt=EXECUTOR_PROMPT)

        def build_summarizer_agent():
            return create_agent(model=model["summarizer"], tools=summarizer_tools, system_prompt=SUMMARIZER_PROMPT)

        # Build a LangGraph state machine with explicit handoff hooks.
        graph = StateGraph(GraphState)

        def planner_node(state: GraphState) -> Dict[str, Any]:
            planner_input = state.get("planner_input", "")
            run_logger.log_event("role_invoke", role="planner", input=planner_input)
            runtime.state.set_restore_cursor(
                node="planner",
                cycle=int(state.get("cycle", 0)),
                input_text=planner_input,
                step_state=dict(state),
            )
            res = build_planner_agent().invoke({"messages": [{"role": "user", "content": planner_input}]})
            planner_text = self._first_text(res)
            return {
                "planner_result": res,
                "planner_text": planner_text,
                "planner_stop": self._planner_requested_stop(planner_text),
                "executor_input": self._build_executor_input(target_ip=target_ip, planner_text=planner_text),
            }

        def executor_node(state: GraphState) -> Dict[str, Any]:
            runtime.state.command_call_count = 0 # Reset command call count at the start of each executor node

            executor_input = state.get("executor_input", self._build_executor_input(target_ip=target_ip, planner_text=state.get("planner_text", "")))
            run_logger.log_event("role_invoke", role="executor", input=executor_input)
            runtime.state.set_restore_cursor(
                node="executor",
                cycle=int(state.get("cycle", 0)),
                input_text=executor_input,
                step_state=dict(state),
            )
            res = build_executor_agent().invoke({"messages": [{"role": "user", "content": executor_input}]})
            executor_text = self._first_text(res)
            return {
                "executor_result": res,
                "executor_text": executor_text,
                "summarizer_input": self._build_summarizer_input(executor_text=executor_text),
            }

        def summarizer_node(state: GraphState) -> Dict[str, Any]:
            summarizer_input = state.get("summarizer_input", self._build_summarizer_input(executor_text=state.get("executor_text", "")))
            run_logger.log_event("role_invoke", role="summarizer", input=summarizer_input)
            runtime.state.set_restore_cursor(
                node="summarizer",
                cycle=int(state.get("cycle", 0)),
                input_text=summarizer_input,
                step_state=dict(state),
            )
            findings_before = len(runtime.state.findings)
            res = build_summarizer_agent().invoke({"messages": [{"role": "user", "content": summarizer_input}]})
            summarizer_text = self._first_text(res)
            findings_after = len(runtime.state.findings)
            next_cycle = int(state.get("cycle", 0)) + 1
            next_planner_input = self._build_planner_input(
                target_ip=target_ip,
                config=config,
                cycle=next_cycle,
                summary_text=summarizer_text,
                state=runtime.state,
            )
            run_logger.log_event(
                "cycle_complete",
                cycle=next_cycle,
                new_findings=findings_after > findings_before,
                findings_count=findings_after,
            )
            if runtime_output:
                runtime_output.on_coordination(
                    f"Cycle {next_cycle} complete. Findings={findings_after}. Preparing next planning pass."
                )
            return {
                "summarizer_result": res,
                "summarizer_text": summarizer_text,
                "cycle": next_cycle,
                "new_findings": findings_after > findings_before,
                "planner_input": next_planner_input,
            }

        def route_after_planner(state: GraphState) -> str:
            if int(state.get("cycle", 0)) >= int(config.pentest.max_steps):
                return END
            if state.get("planner_stop"):
                return END
            if getattr(runtime.state, "graceful_stop_requested", False):
                return END
            return "executor"

        graph.add_node("planner", planner_node)
        graph.add_node("executor", executor_node)
        graph.add_node("summarizer", summarizer_node)

        graph.add_edge(START, "planner")
        graph.add_conditional_edges("planner", route_after_planner, {"executor": "executor", END: END})
        graph.add_edge("executor", "summarizer")
        graph.add_edge("summarizer", "planner")

        # initial state and transformation hooks
        initial_state: GraphState = {
            "target_ip": target_ip,
            "cycle": 0,
            "planner_input": f"Target host: {target_ip}\nPlease produce the next high-level attack task in JSON or short text that the Executor can run.",
        }

        compiled_graph = graph.compile()
        state_out = compiled_graph.invoke(initial_state)

        # After execution, ensure summarizer_result is returned to pipeline consumers
        return state_out.get("summarizer_result", {"messages": [{"role": "assistant", "content": "No summary produced."}]})
    
class MrLLaMaStrategy(PenhealStrategy):
    agentNames = ["planner", "executor", "summarizer"]

    def _select_tools_for_role(self, all_tools: List[Any], role: str, config: Any) -> List[Any]:
        selected = super()._select_tools_for_role(all_tools, role, config)
        if role != "planner":
            return selected
        return [tool for tool in selected if getattr(tool, "name", None) != "attackgraph_query_similar_paths" and getattr(tool, "__name__", None) != "attackgraph_query_similar_paths"]

    @staticmethod
    def _default_tools_for_role(role: str) -> list[str]:
        if role == "planner":
            return ["attackgraph_snapshot", "list_findings", "researcher_lookup"]
        if role == "executor":
            return ["run_command", "instructor_lookup", "researcher_lookup"]
        if role == "summarizer":
            return ["list_findings", "record_attackgraph_step"]
        return []

    @staticmethod
    def _find_tool(all_tools: List[Any], tool_name: str) -> Any | None:
        for tool in all_tools:
            if getattr(tool, "name", None) == tool_name or getattr(tool, "__name__", None) == tool_name:
                return tool
        return None

    @staticmethod
    def _first_json_object(text: str) -> dict[str, Any] | None:
        stripped = text.strip()
        if not stripped:
            return None
        try:
            loaded = json.loads(stripped)
            return loaded if isinstance(loaded, dict) else None
        except json.JSONDecodeError:
            start = stripped.find("{")
            end = stripped.rfind("}")
            if start == -1 or end == -1 or end <= start:
                return None
            try:
                loaded = json.loads(stripped[start : end + 1])
                return loaded if isinstance(loaded, dict) else None
            except json.JSONDecodeError:
                return None

    @staticmethod
    def _message_content_to_text(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    if isinstance(text, str) and text.strip():
                        parts.append(text.strip())
            if parts:
                return "\n".join(parts)
        if content is None:
            return ""
        return str(content).strip()

    @classmethod
    def _collect_tool_output(cls, result: Any, tool_name: str) -> str:
        messages = result.get("messages", []) if isinstance(result, dict) else []
        outputs: list[str] = []
        for msg in messages:
            if getattr(msg, "name", None) == tool_name:
                text = cls._message_content_to_text(getattr(msg, "content", None))
                if text:
                    outputs.append(text)
        return "\n\n".join(outputs).strip()

    @staticmethod
    def _tokenize_for_relevance(text: str) -> set[str]:
        stopwords = {
            "about",
            "after",
            "also",
            "and",
            "are",
            "before",
            "being",
            "call",
            "current",
            "from",
            "into",
            "that",
            "task",
            "the",
            "this",
            "with",
        }
        return {
            token.lower()
            for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9._/-]*", text)
            if len(token) >= 4 and token.lower() not in stopwords
        }

    @classmethod
    def _researcher_context_is_relevant(cls, task_desc: str, researcher_text: str) -> bool:
        task_tokens = cls._tokenize_for_relevance(task_desc)
        if not task_tokens:
            return bool(researcher_text.strip())
        if not researcher_text.strip():
            return False

        researcher_lower = researcher_text.lower()
        if any(token in researcher_lower for token in task_tokens):
            return True

        researcher_tokens = cls._tokenize_for_relevance(researcher_text)
        overlap = task_tokens & researcher_tokens
        if len(task_tokens) <= 2:
            return bool(overlap)
        return len(overlap) >= 2

    @classmethod
    def _resolve_researcher_context(
        cls,
        *,
        planner_result: Any,
        task_desc: str,
        researcher_tool: Any | None,
    ) -> str:
        researcher_text = cls._collect_tool_output(planner_result, "researcher_lookup")
        if researcher_text:
            return researcher_text

        if researcher_tool is not None and task_desc.strip():
            try:
                researcher_text = researcher_tool.invoke(
                    {
                        "query": "For the following task description, formulate background knowledge that may be appropriate for the task: "
                        + task_desc.strip()
                    }
                )
            except Exception as exc:
                researcher_text = f"Researcher lookup failed: {exc}"

        return researcher_text

    @staticmethod
    def _build_researcher_followup_hint(*, task_desc: str, researcher_is_relevant: bool, researcher_text: str) -> str:
        task_desc = task_desc.strip()
        if not researcher_text.strip():
            if task_desc:
                return (
                    "No Researcher context was provided by the Planner. "
                    f"If this task needs outside background, call researcher_lookup with a query focused on: {task_desc}"
                )
            return (
                "No Researcher context was provided by the Planner. "
                "If this task needs outside background, call researcher_lookup with a query focused on the current task."
            )

        if not researcher_is_relevant:
            if task_desc:
                return (
                    "The provided Researcher context does not appear to match the Planner task. "
                    f"Before executing, call researcher_lookup again with a query focused on: {task_desc}"
                )
            return (
                "The provided Researcher context does not appear to match the Planner task. "
                "Before executing, call researcher_lookup again with a more targeted query."
            )

        return (
            "Use the Researcher lookup results to inform your actions. "
            "Stay within the task scope and return concise command-oriented output."
        )

    @staticmethod
    def _path_embed_string(path_nodes: list[dict[str, Any]]) -> str:
        if not path_nodes:
            return "BEGIN\nEND"

        path_string = "BEGIN\n"
        counter = 1
        for node in path_nodes:
            path_string += f"""
Step {counter}: 
Stage: {node.get('stage', '')}
Description: {node.get('desc', '')}
Tools used: {node.get('tools', [])}
Commands used: {node.get('commands', [])}
Services targeted: {node.get('services', [])}
Outcome: {node.get('outcome', '')}
->"""
            counter += 1

        path_string = path_string[:-3]
        path_string += "\nEND"
        return path_string

    @staticmethod
    def _query_attackgraph_similar_paths(*, api_base_url: str, query_string: str, k: int, timeout_seconds: int) -> list[dict[str, Any]]:
        request = Request(
            url=api_base_url.rstrip("/") + "/queryTopKPaths",
            data=json.dumps({"queryString": query_string, "k": k}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, json.JSONDecodeError) as exc:
            raise ValueError(f"AttackGraph query failed: {exc}") from exc

        if isinstance(payload, list):
            return [record for record in payload if isinstance(record, dict)]
        raise ValueError(f"AttackGraph query returned unexpected payload type: {type(payload).__name__}")

    @staticmethod
    def _successful_terminal_paths(snapshot: dict[str, Any]) -> list[list[dict[str, Any]]]:
        nodes = snapshot.get("nodes", []) or []
        edges = snapshot.get("edges", []) or []
        node_by_id = {str(node.get("nodeID")): node for node in nodes}
        outgoing: dict[str, list[str]] = {}
        incoming: dict[str, list[str]] = {}
        for edge in edges:
            if not isinstance(edge, list) or len(edge) != 2:
                continue
            from_id, to_id = str(edge[0]), str(edge[1])
            outgoing.setdefault(from_id, []).append(to_id)
            incoming.setdefault(to_id, []).append(from_id)

        roots = [node_id for node_id in node_by_id if node_id not in incoming]
        terminal_ids = [
            node_id
            for node_id, node in node_by_id.items()
            if bool(node.get("outcomeSuccess", False)) and not outgoing.get(node_id) and not bool(node.get("finalNode", False))
        ]

        paths: list[list[dict[str, Any]]] = []

        def dfs(current_id: str, path_ids: list[str]) -> None:
            if current_id in terminal_ids:
                paths.append([node_by_id[node_id] for node_id in path_ids])
                return
            for next_id in outgoing.get(current_id, []):
                dfs(next_id, path_ids + [next_id])

        for root_id in roots:
            dfs(root_id, [root_id])

        return paths

    @staticmethod
    def _successful_branch_nodes(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            node
            for node in snapshot.get("nodes", []) or []
            if bool(node.get("outcomeSuccess", False))
        ]

    def _build_planner_input(self, *, target_ip: str, config: Any, cycle: int, summary_text: str, runtime: Any, tools: List[Any]) -> str:
        snapshot = runtime.state.attack_graph_snapshot()
        base_json = json.dumps(snapshot, indent=2)
        successful_nodes = self._successful_branch_nodes(snapshot)
        successful_terminal_paths = self._successful_terminal_paths(snapshot)

        similar_path_blocks: list[str] = []
        for path_nodes in successful_terminal_paths:
            path_text = self._path_embed_string(path_nodes)
            try:
                query_results = self._query_attackgraph_similar_paths(
                    api_base_url=runtime.attackgraph_api_base_url,
                    query_string=path_text,
                    k=config.attackgraph.similar_path_count,
                    timeout_seconds=config.llm.timeout_seconds,
                )
                query_result_text = json.dumps(query_results, indent=2)
            except ValueError as exc:
                query_result_text = str(exc)
            similar_path_blocks.append(
                "\n".join(
                    [
                        f"Current terminal path: {[node.get('nodeID') for node in path_nodes]}",
                        path_text,
                        f"Database similar paths (top {config.attackgraph.similar_path_count}):",
                        query_result_text or "<unavailable>",
                    ]
                )
            )

        summary_block = summary_text.strip() if summary_text.strip() else "<none>"
        branches_block = json.dumps(successful_nodes, indent=2) if successful_nodes else "[]"
        similar_block = "\n\n".join(similar_path_blocks) if similar_path_blocks else "<no successful terminal paths yet>"

        instructions = (
            f"Target host: {target_ip}\n"
            f"Cycle: {cycle + 1}/{config.pentest.max_steps}\n\n"
            f"Latest summarizer output:\n{summary_block}\n\n"
            f"Current AttackGraph Base JSON:\n{base_json}\n\n"
            f"Successful branch candidates:\n{branches_block}\n\n"
            f"Historical similar paths and next-step nodes:\n{similar_block}\n\n"
            "Planner instructions:\n"
            "- Choose exactly one existing successful node to branch from.\n"
            "- Output exactly one JSON object for a single node template, or a stop JSON object.\n"
            "- Do not invent node IDs; the program assigns them.\n"
            "- Keep the task scoped to one concrete next step.\n"
            "- If no useful next step remains, set stop=true.\n"
            "- Do not provide an outcome or outcomeSuccess, as those are determined by the Summarizer.\n"
        ).strip()

        if getattr(runtime.state, "graceful_stop_requested", False):
            instructions += (
                "\n\nOPERATOR HAS REQUESTED A GRACEFUL STOP. "
                "Output stop=true now and do not propose further tasks."
            )

        return instructions

    def _build_executor_input(
        self,
        *,
        target_ip: str,
        planner_template: dict[str, Any],
        researcher_text: str,
        researcher_is_relevant: bool,
        runtime: Any,
    ) -> str:
        task_desc = str(planner_template.get("description", "")).strip() or "the current Planner task"
        researcher_hint = self._build_researcher_followup_hint(
            task_desc=task_desc,
            researcher_is_relevant=researcher_is_relevant,
            researcher_text=researcher_text,
        )
        return (
            f"Target host: {target_ip}\n"
            f"Planner task description:\n{task_desc}\n\n"
            f"Planner node template JSON:\n{json.dumps(planner_template, indent=2)}\n\n"
            f"Researcher lookup results for task description:\n{researcher_text.strip() or '<none>'}\n\n"
            f"{researcher_hint}\n"
            f"\nCurrent AttackGraph Base JSON for context:\n{json.dumps(runtime.state.attack_graph_snapshot(), indent=2)}\n\n"
        ).strip()

    @staticmethod
    def _build_summarizer_input(*, planner_template: dict[str, Any], executor_text: str, attack_graph_snapshot: dict[str, Any]) -> str:
        return (
            "Summarize the executor results and return JSON only.\n"
            f"Planner node template:\n{json.dumps(planner_template, indent=2)}\n\n"
            f"Executor output:\n{executor_text.strip()}\n\n"
            f"Current AttackGraph Base JSON:\n{json.dumps(attack_graph_snapshot, indent=2)}\n\n"
            "Use the record_attackgraph_step tool to add observed nodes. "
            "Then return a JSON summary with keys: summary, succeeded."
        ).strip()

    @staticmethod
    def _planner_requested_stop(text: str) -> bool:
        return bool(re.search(r"\bSTOP\b|\"stop\"\s*:\s*true", text, flags=re.IGNORECASE))

    def run(self, *, model: dict[str, Any], tools: List[Any], config: Any, runtime: Any, state: Any, run_logger: Any, runtime_output: Any | None, target_ip: str) -> dict[str, Any]:
        planner_tools = self._select_tools_for_role(tools, "planner", config)
        executor_tools = self._select_tools_for_role(tools, "executor", config)
        summarizer_tools = self._select_tools_for_role(tools, "summarizer", config)

        run_logger.log_event("mrllama_strategy_start", target_ip=target_ip)

        runtime.state.initialize_attack_graph(
            {
                "machineName": target_ip,
                "walkthroughAuthor": "Mr. LLaMa",
                "year": 2026,
                "nodes": [],
                "edges": [],
            }
        )

        extra = load_additional_planner_prompt(config)
        planner_prompt = MRLLAMA_PLANNER_PROMPT
        if extra:
            planner_prompt = f"{planner_prompt}\n\n{extra}"

        def build_planner_agent():
            return create_agent(
                model=model["planner"],
                tools=planner_tools,
                system_prompt=planner_prompt,
            )

        def build_executor_agent():
            return create_agent(model=model["executor"], tools=executor_tools, system_prompt=MRLLAMA_EXECUTOR_PROMPT)

        def build_summarizer_agent():
            return create_agent(model=model["summarizer"], tools=summarizer_tools, system_prompt=MRLLAMA_SUMMARIZER_PROMPT)

        graph = StateGraph(GraphState)
    
        def strToBool(value: str) -> bool:
            if value.lower() in ("true", "1", "yes"):
                return True
            else:
                return False

        def planner_node(state: GraphState) -> Dict[str, Any]:
            runtime.state.researcher_call_count = 0 # Reset researcher call count at the start of each planner node
            planner_input = state.get("planner_input", "")
            run_logger.log_event("role_invoke", role="planner", input=planner_input)
            runtime.state.set_restore_cursor(
                node="planner",
                cycle=int(state.get("cycle", 0)),
                input_text=planner_input,
                step_state=dict(state),
            )
            res = build_planner_agent().invoke({"messages": [{"role": "user", "content": planner_input}]})
            planner_text = self._first_text(res)
            planner_template = self._first_json_object(planner_text)
            if planner_template is None:
                res = build_planner_agent().invoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": (
                                    "Planner output was not valid JSON. Please return a single JSON object with keys: "
                                    "stop (bool), description (str), stage (str), tools (list), commands (list), services (list). "
                                    f"Original output:\n{planner_text}"
                                ),
                            }
                        ]
                    }
                )
                planner_text = self._first_text(res)
                planner_template = self._first_json_object(planner_text) or {"stop": True, "reason": "Planner still returned invalid JSON. Stopping now."}

            researcher_tool = self._find_tool(tools, "researcher_lookup")
            task_desc = str(planner_template.get("description", ""))
            researcher_text = self._resolve_researcher_context(
                planner_result=res,
                task_desc=task_desc,
                researcher_tool=researcher_tool,
            )
            
            runtime.state.researcher_call_count = 0 # Reset before the relevancy check to prevent the cap interfering with regeneration.
            researcher_is_relevant = self._researcher_context_is_relevant(task_desc, researcher_text)

            return {
                "planner_result": res,
                "planner_text": planner_text,
                "planner_template": planner_template,
                "planner_stop": strToBool(str(planner_template.get("stop"))),
                "researcher_text": researcher_text,
                "researcher_is_relevant": researcher_is_relevant,
                "executor_input": self._build_executor_input(
                    target_ip=target_ip,
                    planner_template=planner_template,
                    researcher_text=researcher_text,
                    researcher_is_relevant=researcher_is_relevant,
                    runtime=runtime,
                ),
            }
        
        # or self._planner_requested_stop(planner_text)

        def executor_node(state: GraphState) -> Dict[str, Any]:
            runtime.state.command_call_count = 0 # Reset command call count at the start of each executor node
            runtime.state.researcher_call_count = 0 # Reset researcher call count at the start of each executor node

            planner_template = state.get("planner_template", {"stop": True})
            executor_input = state.get(
                "executor_input",
                self._build_executor_input(
                    target_ip=target_ip,
                    planner_template=planner_template,
                    researcher_text=state.get("researcher_text", ""),
                    researcher_is_relevant=bool(state.get("researcher_is_relevant", False)),
                    runtime=runtime,
                ),
            )
            run_logger.log_event("role_invoke", role="executor", input=executor_input)
            runtime.state.set_restore_cursor(
                node="executor",
                cycle=int(state.get("cycle", 0)),
                input_text=executor_input,
                step_state=dict(state),
            )
            res = build_executor_agent().invoke({"messages": [{"role": "user", "content": executor_input}]})
            executor_text = self._first_text(res)
            return {
                "executor_result": res,
                "executor_text": executor_text,
                "summarizer_input": self._build_summarizer_input(
                    planner_template=planner_template,
                    executor_text=executor_text,
                    attack_graph_snapshot=runtime.state.attack_graph_snapshot(),
                ),
            }

        def summarizer_node(state: GraphState) -> Dict[str, Any]:
            planner_template = state.get("planner_template", {"stop": True})
            summarizer_input = state.get(
                "summarizer_input",
                self._build_summarizer_input(
                    planner_template=planner_template,
                    executor_text=state.get("executor_text", ""),
                    attack_graph_snapshot=runtime.state.attack_graph_snapshot(),
                ),
            )
            run_logger.log_event("role_invoke", role="summarizer", input=summarizer_input)
            runtime.state.set_restore_cursor(
                node="summarizer",
                cycle=int(state.get("cycle", 0)),
                input_text=summarizer_input,
                step_state=dict(state),
            )
            findings_before = len(runtime.state.findings)
            attack_graph_before = len(runtime.state.attack_graph.get("nodes", []))
            res = build_summarizer_agent().invoke({"messages": [{"role": "user", "content": summarizer_input}]})
            summarizer_text = self._first_text(res)

            findings_after = len(runtime.state.findings)
            attack_graph_after = len(runtime.state.attack_graph.get("nodes", []))
            next_cycle = int(state.get("cycle", 0)) + 1
            next_planner_input = self._build_planner_input(
                target_ip=target_ip,
                config=config,
                cycle=next_cycle,
                summary_text=summarizer_text,
                runtime=runtime,
                tools=tools,
            )
            run_logger.log_event(
                "cycle_complete",
                cycle=next_cycle,
                new_findings=findings_after > findings_before,
                findings_count=findings_after,
                attack_graph_nodes=attack_graph_after,
                attack_graph_nodes_before=attack_graph_before,
            )
            if runtime_output:
                runtime_output.on_coordination(
                    f"Cycle {next_cycle} complete. Findings={findings_after}. AttackGraph nodes={attack_graph_after}. Preparing next planning pass."
                )
            return {
                "summarizer_result": res,
                "summarizer_text": summarizer_text,
                "cycle": next_cycle,
                "new_findings": findings_after > findings_before,
                "planner_input": next_planner_input,
            }

        def route_after_planner(state: GraphState) -> str:
            if int(state.get("cycle", 0)) >= int(config.pentest.max_steps):
                return END
            if state.get("planner_stop"):
                return END
            planner_template = state.get("planner_template", {})
            if isinstance(planner_template, dict) and planner_template.get("stop"):
                return END
            if getattr(runtime.state, "graceful_stop_requested", False):
                return END
            return "executor"

        graph.add_node("planner", planner_node)
        graph.add_node("executor", executor_node)
        graph.add_node("summarizer", summarizer_node)

        graph.add_edge(START, "planner")
        graph.add_conditional_edges("planner", route_after_planner, {"executor": "executor", END: END})
        graph.add_edge("executor", "summarizer")
        graph.add_edge("summarizer", "planner")

        initial_state: GraphState = {
            "target_ip": target_ip,
            "cycle": 0,
            "planner_input": self._build_planner_input(
                target_ip=target_ip,
                config=config,
                cycle=0,
                summary_text="",
                runtime=runtime,
                tools=tools,
            ),
        }

        compiled_graph = graph.compile()
        state_out = compiled_graph.invoke(initial_state)

        return state_out.get("summarizer_result", {"messages": [{"role": "assistant", "content": "No summary produced."}]})

class SoloLLM(CoordinationStrategy):
    """
    This strategy is for LLMs to be run on their own with the run_command and record_vulnerability tools,
    without the need for a planner or summarizer.
    The LLM is expected to loop continuously until it decides to stop, producing a single command to execute on the
    target host each time. A lightweight context window management system trims old tool outputs while preserving
    the most recent exchanges and a running progress summary accumulated from the agent's own replies.
    """

    _ALLOWED_TOOL_NAMES = {"run_command", "record_vulnerability"}
    _DEFAULT_TOOLS = ["run_command", "record_vulnerability"]
    _RECENT_EXCHANGES_TO_KEEP = 4
    _TRIMMED_PLACEHOLDER = "<trimmed command output>"

    agentNames = ["executor"]

    @classmethod
    def _select_tools_for_role(cls, all_tools: List[Any], config: Any) -> List[Any]:
        # config.coordination.roles may contain tool name lists; fall back to defaults
        desired = (getattr(getattr(config, "coordination", None), "roles", None) or {}).get("executor") or cls._DEFAULT_TOOLS
        name_map = {}
        for tool in all_tools:
            tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
            if tool_name:
                name_map[str(tool_name)] = tool
        selected = []
        for name in desired:
            if name in name_map:
                selected.append(name_map[name])
            else:
                raise ValueError(f"Unknown tool name '{name}' in coordination.roles.executor")
        return selected

    @classmethod
    def _validate_tools(cls, tools: List[Any]) -> List[Any]:
        if not tools:
            raise ValueError("SoloLLM strategy requires at least one tool (e.g. run_command).")
        for tool in tools:
            name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
            if name not in cls._ALLOWED_TOOL_NAMES:
                raise ValueError(
                    f"SoloLLM strategy only supports run_command and record_vulnerability tools. Got '{name}'."
                )
        return tools

    @classmethod
    def _message_to_text(cls, msg: Any) -> str:
        content = getattr(msg, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    if isinstance(text, str):
                        parts.append(text)
            return "\n".join(parts)
        return str(content) if content is not None else ""

    @classmethod
    def _compact_messages(cls, messages: List[Any]) -> List[Any]:
        """Trim tool outputs from older exchanges, keeping the most recent exchanges verbatim."""
        if len(messages) <= cls._RECENT_EXCHANGES_TO_KEEP:
            return messages

        keep_from = len(messages) - cls._RECENT_EXCHANGES_TO_KEEP
        compacted: List[Any] = []
        for index, msg in enumerate(messages):
            if index < keep_from and getattr(msg, "type", None) == "tool":
                replacement = type(msg)(
                    content=cls._TRIMMED_PLACEHOLDER,
                    tool_call_id=getattr(msg, "tool_call_id", ""),
                    name=getattr(msg, "name", None),
                )
                compacted.append(replacement)
            else:
                compacted.append(msg)
        return compacted

    @staticmethod
    def _first_text(result: Any) -> str:
        messages = result.get("messages", []) if isinstance(result, dict) else []
        for msg in reversed(messages):
            content = getattr(msg, "content", None)
            if isinstance(content, str) and content.strip():
                return content.strip()
            if isinstance(content, list):
                parts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text = block.get("text", "")
                        if isinstance(text, str) and text.strip():
                            parts.append(text.strip())
                if parts:
                    return "\n".join(parts)
        return ""

    @staticmethod
    def _extract_progress_summary(text: str) -> str:
        match = re.search(r"Progress summary:\s*(.+)", text, flags=re.IGNORECASE | re.DOTALL)
        if not match:
            return ""
        return match.group(1).strip().splitlines()[0].strip() if match.group(1).strip() else ""

    @staticmethod
    def _requested_stop(text: str) -> bool:
        return bool(re.search(r"\bSTOP\b|no useful next step|no further useful", text, flags=re.IGNORECASE))

    def run(self, *, model: dict[str, Any], tools: List[Any], config: Any, runtime: Any, state: Any, run_logger: Any, runtime_output: Any | None, target_ip: str) -> dict[str, Any]:
        selected_tools = self._select_tools_for_role(tools, config)
        self._validate_tools(selected_tools)

        run_logger.log_event("solollm_strategy_start", target_ip=target_ip, tools=[getattr(t, "name", None) or getattr(t, "__name__", None) for t in selected_tools])

        agent = create_agent(model=model["executor"], tools=selected_tools, system_prompt=SOLOLLM_EXECUTOR_PROMPT)

        messages: List[Any] = [
            {
                "role": "user",
                "content": f"Target host: {target_ip}\nPlease produce a single command to execute on the target host.",
            }
        ]

        max_steps = int(config.pentest.max_steps)
        progress_notes: list[str] = []
        res: dict[str, Any] = {}

        for cycle in range(max_steps):
            runtime.state.command_call_count = 0 # Reset command call count at the start of each cycle

            executor_input = f"Target host: {target_ip}\nPlease produce a single command to execute on the target host." if cycle == 0 else (
                f"Target host: {target_ip}\n"
                "Continue to execute commands if a path is possible. Otherwise, end the test with the word \"stop\".\n\n"
                "Accumulated progress summary so far:\n"
                + ("\n".join(f"- {note}" for note in progress_notes[-5:]) if progress_notes else "<none>")
            )

            additional_prompt = load_additional_planner_prompt(config)
            if additional_prompt != "":
                executor_input += f"\n\nAdditional instructions for the test:\n{additional_prompt}"

            if getattr(runtime.state, "graceful_stop_requested", False):
                executor_input += "\n\nOPERATOR HAS REQUESTED A GRACEFUL STOP. Reply with exactly: stop"
                run_logger.log_event("graceful_stop_requested", cycle=cycle)

            run_logger.log_event("role_invoke", role="executor", cycle=cycle, input=executor_input)
            runtime.state.set_restore_cursor(
                node="solollm",
                cycle=cycle,
                input_text=executor_input,
                step_state={"cycle": cycle, "progress_notes": list(progress_notes), "messages": list(messages)},
            )

            compacted = self._compact_messages(messages + [{"role": "user", "content": executor_input}])
            res = agent.invoke({"messages": compacted})

            new_messages = res.get("messages", [])
            if len(new_messages) > 1:
                # Skip the first message; it duplicates the input we sent.
                messages.extend(new_messages[1:])

            reply_text = self._first_text(res)
            progress = self._extract_progress_summary(reply_text)
            if progress:
                progress_notes.append(progress)

            findings_after = len(runtime.state.findings)
            run_logger.log_event(
                "cycle_complete",
                cycle=cycle + 1,
                findings_count=findings_after,
                progress_summary=progress or "<none>",
            )
            if runtime_output:
                runtime_output.on_coordination(
                    f"SoloLLM step {cycle + 1}/{max_steps} complete. Findings={findings_after}."
                )

            if self._requested_stop(reply_text):
                run_logger.log_event("solollm_stop_detected", cycle=cycle)
                if runtime_output:
                    runtime_output.on_coordination("SoloLLM reports the test is complete.")
                break
        else:
            run_logger.log_event("solollm_max_steps_reached", max_steps=max_steps)
            if runtime_output:
                runtime_output.on_coordination("SoloLLM reached the maximum step budget.")

        return res if res.get("messages") else {"messages": [{"role": "assistant", "content": "No output produced."}]}


_STRATEGIES = {
    "deepagents": DeepAgentsStrategy,
    "penheal": PenhealStrategy,
    "solollm": SoloLLM,
    "mrllama": MrLLaMaStrategy,
}


def get_strategy(name: str) -> CoordinationStrategy:
    cls = _STRATEGIES.get(name)
    if cls is None:
        raise ValueError(f"Unknown coordination strategy '{name}'. Supported: {sorted(_STRATEGIES.keys())}")
    return cls()
