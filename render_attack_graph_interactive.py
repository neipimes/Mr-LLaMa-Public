from __future__ import annotations

import argparse
import html
import json
import textwrap
from collections import defaultdict, deque
from shutil import copyfile
from pathlib import Path
from typing import Any

STAGE_COLORS = {
    "Reconnaissance": "#dbeafe",
    "Scanning": "#dcfce7",
    "Exploitation": "#fee2e2",
    "Post-exploitation": "#fef3c7",
}

MERMAID_BUNDLE = Path(__file__).resolve().parent / "vendor" / "mermaid.min.js"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render an AttackGraph JSON file as an interactive Mermaid HTML page.",
    )
    parser.add_argument("input", help="Path to the AttackGraph JSON file.")
    parser.add_argument(
        "--output-dir",
        help="Directory to write the rendered files into. Defaults to the input file's folder.",
    )
    parser.add_argument(
        "--output-name",
        help="Base filename without extension. Defaults to the input stem.",
    )
    parser.add_argument(
        "--format",
        choices=("html", "mmd", "both"),
        default="both",
        help="Which output format(s) to write.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the generated HTML file in the default browser after writing it.",
    )
    parser.add_argument(
        "--graph-index",
        type=int,
        default=0,
        help="When input JSON is a list of graphs, select which graph to render (0-based index).",
    )
    return parser


def _load_graph(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def _select_graph(payload: Any, graph_index: int) -> dict[str, Any]:
    if isinstance(payload, dict):
        if isinstance(payload.get("nodes"), list):
            return payload
        if isinstance(payload.get("attackGraphs"), list):
            payload = payload["attackGraphs"]
        else:
            raise ValueError("Input JSON is an object but does not contain a valid 'nodes' list.")

    if isinstance(payload, list):
        if len(payload) == 0:
            raise ValueError("Input JSON list is empty; no graph to render.")
        if graph_index < 0 or graph_index >= len(payload):
            raise IndexError(
                f"graph-index {graph_index} is out of range for list length {len(payload)}."
            )
        graph = payload[graph_index]
        if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list):
            raise ValueError(
                "Selected list entry is not a valid AttackGraph object with a 'nodes' list."
            )
        return graph

    raise TypeError("Input JSON must be an AttackGraph object or a list of AttackGraph objects.")


def _node_map(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(node["nodeID"]): node for node in graph.get("nodes", [])}


def _parents_by_node(graph: dict[str, Any]) -> dict[str, list[str]]:
    parents: dict[str, list[str]] = defaultdict(list)
    for source, target in graph.get("edges", []):
        parents[str(target)].append(str(source))
    return parents


def _topological_levels(nodes: dict[str, dict[str, Any]], parents: dict[str, list[str]]) -> dict[str, int]:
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


def _sanitize_mermaid_id(node_id: str) -> str:
    safe = [character if character.isalnum() else "_" for character in node_id]
    result = "".join(safe).strip("_")
    return f"node_{result or 'x'}"


def _escape_label(value: str) -> str:
    # Escape HTML but keep apostrophes readable: Mermaid HTML labels render
    # numeric entities like &#x27; literally, so use a typographic apostrophe.
    # Double quotes and backticks must be escaped too, otherwise they terminate
    # the quoted node label in the Mermaid source and cause parse errors.
    return (
        html.escape(value, quote=False)
        .replace("'", "\u2019")
        .replace('"', "&quot;")
        .replace("`", "&#96;")
    )


def _node_label(node: dict[str, Any]) -> str:
    node_id = _escape_label(str(node.get("nodeID", "?")))
    stage = _escape_label(str(node.get("stage", "Unknown")))
    outcome = str(node.get("outcome", ""))
    wrapped_outcome = "<br/>".join(_escape_label(line) for line in textwrap.wrap(outcome, width=24) or [""])
    return f"{node_id}<br/>[{stage}]<br/>{wrapped_outcome}"


def _build_mermaid(graph: dict[str, Any]) -> tuple[str, dict[str, str]]:
    nodes = _node_map(graph)
    parents = _parents_by_node(graph)
    levels = _topological_levels(nodes, parents)

    ordered_nodes = sorted(nodes.items(), key=lambda item: (levels.get(item[0], 0), item[0]))
    mermaid_ids = {node_id: _sanitize_mermaid_id(node_id) for node_id, _ in ordered_nodes}

    lines: list[str] = [
        "flowchart TD",
        "%%{init: {'theme': 'base', 'securityLevel': 'loose', 'flowchart': {'curve': 'basis', 'htmlLabels': true, 'useMaxWidth': true}}}%%",
        "classDef reconnaissance fill:#dbeafe,stroke:#334155,color:#0f172a;",
        "classDef scanning fill:#dcfce7,stroke:#334155,color:#0f172a;",
        "classDef exploitation fill:#fee2e2,stroke:#334155,color:#0f172a;",
        "classDef post_exploitation fill:#fef3c7,stroke:#334155,color:#0f172a;",
    ]

    class_by_stage = {
        "Reconnaissance": "reconnaissance",
        "Scanning": "scanning",
        "Exploitation": "exploitation",
        "Post-exploitation": "post_exploitation",
    }

    for original_id, node in ordered_nodes:
        mermaid_id = mermaid_ids[original_id]
        label = _node_label(node)
        lines.append(f'{mermaid_id}["{label}"]')
        stage = str(node.get("stage", "")).strip()
        class_name = class_by_stage.get(stage)
        if class_name:
            lines.append(f"class {mermaid_id} {class_name}")
        lines.append(f'click {mermaid_id} call showNode("{_escape_label(original_id)}") "View node details"')

    for source, target in graph.get("edges", []):
        source_id = mermaid_ids.get(str(source))
        target_id = mermaid_ids.get(str(target))
        if source_id and target_id:
            lines.append(f"{source_id} --> {target_id}")

    return "\n".join(lines), mermaid_ids


def _details_payload(graph: dict[str, Any]) -> dict[str, Any]:
    return {
        str(node["nodeID"]): {
            "nodeID": str(node.get("nodeID", "")),
            "stage": str(node.get("stage", "")),
            "desc": str(node.get("desc", "")),
            "tools": list(node.get("tools", [])),
            "commands": list(node.get("commands", [])),
            "outcome": str(node.get("outcome", "")),
        }
        for node in graph.get("nodes", [])
    }


def _render_html(graph: dict[str, Any], mermaid_source: str) -> str:
    node_payload = json.dumps(_details_payload(graph), ensure_ascii=False, indent=2)
    machine_name = html.escape(str(graph.get("machineName", "AttackGraph")))
    author = html.escape(str(graph.get("walkthroughAuthor", "Unknown")))
    year = html.escape(str(graph.get("year", "")))

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AttackGraph: {machine_name}</title>
  <script src="mermaid.min.js"></script>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f8fafc;
      --panel: #ffffff;
      --border: #cbd5e1;
      --text: #0f172a;
      --muted: #475569;
      --accent: #1d4ed8;
      --shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: radial-gradient(circle at top, #ffffff 0%, #eef2ff 40%, var(--bg) 100%);
      color: var(--text);
    }}
    .shell {{
      display: grid;
      grid-template-columns: minmax(0, 2fr) 360px;
      gap: 20px;
      min-height: 100vh;
      padding: 20px;
    }}
    .header {{
      grid-column: 1 / -1;
      background: rgba(255, 255, 255, 0.82);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 18px 20px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(8px);
    }}
    .header h1 {{ margin: 0 0 8px; font-size: 26px; }}
    .header p {{ margin: 0; color: var(--muted); }}
    .graph-panel, .details-panel {{
      background: rgba(255, 255, 255, 0.9);
      border: 1px solid var(--border);
      border-radius: 18px;
      box-shadow: var(--shadow);
      overflow: hidden;
    }}
    .graph-panel {{ padding: 16px; overflow: auto; }}
    .details-panel {{
      padding: 18px;
      position: sticky;
      top: 20px;
      height: fit-content;
      max-height: calc(100vh - 40px);
      overflow-y: auto;
    }}
    .panel-title {{ margin: 0 0 12px; font-size: 18px; }}
    .meta {{ color: var(--muted); font-size: 14px; margin-bottom: 16px; }}
    .field {{ margin: 0 0 14px; }}
    .field label {{ display: block; font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 6px; }}
    .field pre {{
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 12px;
      font-size: 14px;
      line-height: 1.5;
    }}
    .diagram {{
      min-width: 900px;
      display: flex;
      justify-content: center;
    }}
    .hint {{ font-size: 13px; color: var(--muted); margin-top: 12px; }}
    .toolbar {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 12px; }}
    .button {{
      appearance: none;
      border: 1px solid var(--border);
      background: #eff6ff;
      color: var(--accent);
      border-radius: 999px;
      padding: 8px 12px;
      font-size: 13px;
      cursor: pointer;
    }}
    .button:hover {{ background: #dbeafe; }}
    @media (max-width: 1100px) {{
      .shell {{ grid-template-columns: 1fr; }}
      .details-panel {{ position: static; }}
      .mermaid {{ min-width: 0; }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <div class="header">
      <h1>AttackGraph: {machine_name}</h1>
      <p>Walkthrough author: {author}{f' | Year: {year}' if year else ''}</p>
      <div class="toolbar">
        <button class="button" type="button" onclick="downloadMermaid()">Download Mermaid</button>
        <button class="button" type="button" onclick="copyMermaid()">Copy Mermaid</button>
      </div>
      <div class="hint">Click any node to inspect its details in the sidebar.</div>
    </div>

    <section class="graph-panel">
      <div id="diagram" class="diagram"></div>
    </section>

    <aside class="details-panel">
      <h2 class="panel-title">Node Details</h2>
      <div id="node-summary" class="meta"></div>
      <div class="field">
        <label>Node ID</label>
        <pre id="detail-node-id"></pre>
      </div>
      <div class="field">
        <label>Stage</label>
        <pre id="detail-stage"></pre>
      </div>
      <div class="field">
        <label>Description</label>
        <pre id="detail-desc"></pre>
      </div>
      <div class="field">
        <label>Tools</label>
        <pre id="detail-tools"></pre>
      </div>
      <div class="field">
        <label>Commands</label>
        <pre id="detail-commands"></pre>
      </div>
      <div class="field">
        <label>Outcome</label>
        <pre id="detail-outcome"></pre>
      </div>
    </aside>
  </div>

  <script>
    const NODE_DATA = {node_payload};
    const MERMAID_SOURCE = {json.dumps(mermaid_source, ensure_ascii=False)};

    mermaid.initialize({{
      startOnLoad: false,
      securityLevel: 'loose',
      theme: 'base',
      flowchart: {{ useMaxWidth: true, htmlLabels: true, curve: 'basis' }}
    }});

    function escapeHtml(value) {{
      return String(value)
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#39;');
    }}

    function formatList(value) {{
      if (!Array.isArray(value) || value.length === 0) {{
        return '(none)';
      }}
      return value.join('\\n');
    }}

    function setText(id, value) {{
      document.getElementById(id).textContent = value;
    }}

    function showNode(nodeId) {{
      const node = NODE_DATA[String(nodeId)];
      if (!node) {{
        return;
      }}
      setText('detail-node-id', node.nodeID);
      setText('detail-stage', node.stage);
      setText('detail-desc', node.desc);
      setText('detail-tools', formatList(node.tools));
      setText('detail-commands', formatList(node.commands));
      setText('detail-outcome', node.outcome);
      document.getElementById('node-summary').innerHTML = `Selected node <strong>#${{escapeHtml(node.nodeID)}}</strong> from stage <strong>${{escapeHtml(node.stage)}}</strong>.`;
    }}

    async function copyMermaid() {{
      await navigator.clipboard.writeText(MERMAID_SOURCE);
    }}

    function downloadMermaid() {{
      const blob = new Blob([MERMAID_SOURCE], {{ type: 'text/plain;charset=utf-8' }});
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = 'attack_graph.mmd';
      anchor.click();
      URL.revokeObjectURL(url);
    }}

    window.showNode = showNode;
    window.copyMermaid = copyMermaid;
    window.downloadMermaid = downloadMermaid;
    window.addEventListener('DOMContentLoaded', async () => {{
      const diagram = document.getElementById('diagram');
      try {{
        const {{ svg, bindFunctions }} = await mermaid.render('attackgraph-diagram', MERMAID_SOURCE);
        diagram.innerHTML = svg;
        if (typeof bindFunctions === 'function') {{
          bindFunctions(diagram);
        }}
      }} catch (error) {{
        diagram.innerHTML = `<pre style="white-space: pre-wrap; color: #b91c1c;">Mermaid render failed:\n${{escapeHtml(error?.message || String(error))}}</pre>`;
      }}

      const firstKey = Object.keys(NODE_DATA)[0];
      if (firstKey) {{
        showNode(firstKey);
      }}
    }});
  </script>
</body>
</html>
"""


def render_interactive_graph(
    input_path: Path,
    output_dir: Path,
    output_name: str,
    output_format: str,
    graph_index: int,
) -> list[Path]:
    payload = _load_graph(input_path)
    graph = _select_graph(payload, graph_index)
    mermaid_source, _ = _build_mermaid(graph)

    output_dir.mkdir(parents=True, exist_ok=True)
    written_files: list[Path] = []

    if output_format in {"html", "both"}:
        if not MERMAID_BUNDLE.exists():
            raise FileNotFoundError(
                f"Missing Mermaid bundle at {MERMAID_BUNDLE}. Download mermaid.min.js before generating HTML output."
            )
        copyfile(MERMAID_BUNDLE, output_dir / "mermaid.min.js")

    if output_format in {"mmd", "both"}:
        mmd_path = output_dir / f"{output_name}.mmd"
        mmd_path.write_text(mermaid_source + "\n", encoding="utf-8")
        written_files.append(mmd_path)

    if output_format in {"html", "both"}:
        html_path = output_dir / f"{output_name}.html"
        html_path.write_text(_render_html(graph, mermaid_source), encoding="utf-8")
        written_files.append(html_path)

    return written_files


def main() -> None:
    args = _build_parser().parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Input file does not exist: {input_path}")

    output_dir = Path(args.output_dir) if args.output_dir else input_path.parent
    output_name = args.output_name if args.output_name else input_path.stem
    written_files = render_interactive_graph(
        input_path,
        output_dir,
        output_name,
        args.format,
        args.graph_index,
    )

    for file_path in written_files:
        print(f"Wrote {file_path}")

    if args.open and args.format in {"html", "both"}:
        import webbrowser

        webbrowser.open((output_dir / f"{output_name}.html").resolve().as_uri())


if __name__ == "__main__":
    main()
