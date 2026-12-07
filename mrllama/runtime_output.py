from __future__ import annotations

from pathlib import Path


class RuntimeOutput:
    """Render concise operator-facing runtime updates for non-debug runs."""

    def __init__(self) -> None:
        self.max_preview_chars = 1200
        self.max_preview_lines = 20

    @staticmethod
    def _first_words(text: str, count: int = 10) -> str:
        words = text.split()
        if not words:
            return "<empty>"
        selected = words[:count]
        suffix = " ..." if len(words) > count else ""
        return " ".join(selected) + suffix

    @staticmethod
    def _line_count(text: str) -> int:
        if not text:
            return 0
        return len(text.splitlines())

    def _truncate(self, text: str) -> str:
        if not text:
            return "<empty>"

        lines = text.splitlines()
        clipped_lines = lines[: self.max_preview_lines]
        clipped = "\n".join(clipped_lines)

        truncated = False
        if len(lines) > self.max_preview_lines:
            truncated = True

        if len(clipped) > self.max_preview_chars:
            clipped = clipped[: self.max_preview_chars]
            truncated = True

        if truncated:
            return clipped + "\n...<truncated>"
        return clipped

    def on_run_start(self, *, target_ip: str, max_steps: int) -> None:
        print(f"[run] target={target_ip} max_steps={max_steps}", flush=True)

    def on_coordination(self, message: str) -> None:
        print(f"[coordination] {message}", flush=True)

    def on_executor_task_start(self, *, step_id: str, description: str) -> None:
        print(f"[executor] task {step_id}: {description}", flush=True)

    def on_command_start(self, *, command: str, timeout_seconds: int, working_dir: Path) -> None:
        print(
            f"[command] start timeout={timeout_seconds}s cwd={working_dir} cmd={command}",
            flush=True,
        )

    def on_command_complete(self, *, return_code: int, stdout: str, stderr: str) -> None:
        stdout_lines = self._line_count(stdout)
        stderr_lines = self._line_count(stderr)
        stdout_chars = len(stdout)
        stderr_chars = len(stderr)

        print(
            "[command] complete "
            f"exit_code={return_code} "
            f"stdout={stdout_lines} lines/{stdout_chars} chars "
            f"stderr={stderr_lines} lines/{stderr_chars} chars",
            flush=True,
        )

        print(f"[command][stdout]\n{self._truncate(stdout.strip())}", flush=True)
        print(f"[command][stderr]\n{self._truncate(stderr.strip())}", flush=True)

    def on_rag_lookup(self, *, query: str, top_k: int) -> None:
        print(
            f"[rag] lookup top_k={top_k} query_preview={self._first_words(query, count=10)}",
            flush=True,
        )

    def on_rag_item(
        self,
        *,
        index: int,
        source: str,
        page: str,
        chunk_index: str,
        score: str,
        text: str,
    ) -> None:
        first_10 = self._first_words(text, count=10)
        print(
            f"[rag][{index}] score={score} source={source} page={page} chunk={chunk_index} preview={first_10}",
            flush=True,
        )
