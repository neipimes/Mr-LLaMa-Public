from __future__ import annotations

import argparse
import json
import textwrap
from collections import defaultdict, deque
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


STAGE_COLORS = {
    "Reconnaissance": "#dbeafe",
    "Scanning": "#dcfce7",
    "Exploitation": "#fee2e2",
    "Post-exploitation": "#fef3c7",
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render an AttackGraph JSON file to a PNG image.",
    )
    parser.add_argument(
        "input",
        help="Path to the AttackGraph JSON file.",
    )
    parser.add_argument(
        "--output",
        help="Path to the output image file. Defaults to the input name with .png.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the rendered graph in a window after saving.",
    )
    return parser


def _load_graph(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _node_map(graph: dict) -> dict[str, dict]:
    return {str(node["nodeID"]): node for node in graph.get("nodes", [])}


def _parents_by_node(graph: dict) -> dict[str, list[str]]:
    parents: dict[str, list[str]] = defaultdict(list)
    for source, target in graph.get("edges", []):
        parents[str(target)].append(str(source))
    return parents


def _topological_levels(nodes: dict[str, dict], parents: dict[str, list[str]]) -> dict[str, int]:
    children: dict[str, list[str]] = defaultdict(list)
    indegree: dict[str, int] = {node_id: 0 for node_id in nodes}

    for child, parent_list in parents.items():
        indegree.setdefault(child, 0)
        for parent in parent_list:
            children[parent].append(child)
            indegree[child] = indegree.get(child, 0) + 1

    level: dict[str, int] = {node_id: 0 for node_id, count in indegree.items() if count == 0}
    queue = deque([node_id for node_id, count in indegree.items() if count == 0])

    while queue:
        parent = queue.popleft()
        parent_level = level.get(parent, 0)
        for child in children.get(parent, []):
            level[child] = max(level.get(child, 0), parent_level + 1)
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)

    for node_id in nodes:
        level.setdefault(node_id, 0)

    return level


def _wrap_node_text(node: dict) -> str:
    node_id = str(node.get("nodeID", "?"))
    stage = str(node.get("stage", "Unknown"))
    desc = str(node.get("desc", ""))
    wrapped_desc = textwrap.fill(desc, width=24)
    return f"{node_id}\n[{stage}]\n{wrapped_desc}"


def _compute_positions(nodes: dict[str, dict], parents: dict[str, list[str]]) -> dict[str, tuple[float, float]]:
    levels = _topological_levels(nodes, parents)
    grouped: dict[int, list[str]] = defaultdict(list)
    for node_id, level in levels.items():
        grouped[level].append(node_id)

    positions: dict[str, tuple[float, float]] = {}
    y_step = 3.2
    x_step = 4.2

    for level in sorted(grouped):
        ids = sorted(grouped[level], key=lambda item: (len(parents.get(item, [])), item))
        count = len(ids)
        if count == 1:
            xs = [0.0]
        else:
            start = -((count - 1) * x_step) / 2
            xs = [start + index * x_step for index in range(count)]

        y = -level * y_step
        for node_id, x in zip(ids, xs):
            positions[node_id] = (x, y)

    return positions


def render_graph(input_path: Path, output_path: Path, show: bool) -> None:
    graph = _load_graph(input_path)
    nodes = _node_map(graph)
    parents = _parents_by_node(graph)
    positions = _compute_positions(nodes, parents)

    if not nodes:
        raise ValueError(f"No nodes found in {input_path}")

    fig, ax = plt.subplots(figsize=(max(14, len(nodes) * 1.0), max(10, len(nodes) * 0.75)))
    ax.set_axis_off()

    for source, target in graph.get("edges", []):
        source_id = str(source)
        target_id = str(target)
        if source_id not in positions or target_id not in positions:
            continue

        x1, y1 = positions[source_id]
        x2, y2 = positions[target_id]
        arrow = FancyArrowPatch(
            (x1, y1 - 0.45),
            (x2, y2 + 0.45),
            arrowstyle="->",
            mutation_scale=15,
            linewidth=1.5,
            color="#475569",
            connectionstyle="arc3,rad=0.0",
            zorder=1,
        )
        ax.add_patch(arrow)

    for node_id, node in nodes.items():
        x, y = positions[node_id]
        stage = str(node.get("stage", "Unknown"))
        color = STAGE_COLORS.get(stage, "#e5e7eb")
        box = FancyBboxPatch(
            (x - 2.1, y - 1.05),
            4.2,
            2.1,
            boxstyle="round,pad=0.2,rounding_size=0.15",
            linewidth=1.5,
            edgecolor="#334155",
            facecolor=color,
            zorder=2,
        )
        ax.add_patch(box)
        ax.text(
            x,
            y,
            _wrap_node_text(node),
            ha="center",
            va="center",
            fontsize=8.5,
            color="#0f172a",
            zorder=3,
        )

    all_x = [x for x, _ in positions.values()]
    all_y = [y for _, y in positions.values()]
    ax.set_xlim(min(all_x) - 3.0, max(all_x) + 3.0)
    ax.set_ylim(min(all_y) - 2.0, max(all_y) + 2.0)
    ax.set_title(
        f"AttackGraph: {graph.get('machineName', input_path.stem)}",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Input file does not exist: {input_path}")

    output_path = Path(args.output) if args.output else input_path.with_suffix(".png")
    render_graph(input_path, output_path, args.show)
    print(f"Saved graph to {output_path}")


if __name__ == "__main__":
    main()