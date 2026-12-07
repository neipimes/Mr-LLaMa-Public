from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler


class RunLogger:
    """Write structured JSONL runtime logs for each PenHeal run."""

    def __init__(
        self,
        run_dir: Path,
        *,
        filename_prefix: str = "events",
        level: str = "INFO",
        echo_to_console: bool = True,
    ) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.echo_to_console = echo_to_console

        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        self.log_path = self.run_dir / f"{filename_prefix}_{stamp}.jsonl"

        self._logger = logging.getLogger(f"penheal.run.{self.log_path.as_posix()}")
        self._logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        self._logger.propagate = False

        for handler in list(self._logger.handlers):
            self._logger.removeHandler(handler)

        handler = logging.FileHandler(self.log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger.addHandler(handler)

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    @staticmethod
    def _shorten(value: str, limit: int = 4000) -> str:
        if len(value) <= limit:
            return value
        return value[:limit] + "...<truncated>"

    @staticmethod
    def _to_jsonable(value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, dict):
            return {str(key): RunLogger._to_jsonable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [RunLogger._to_jsonable(item) for item in value]
        text = str(value)
        return RunLogger._shorten(text, limit=4000)

    def log_event(self, event_type: str, **payload: Any) -> None:
        event = {
            "timestamp": self._now(),
            "event_type": event_type,
            "payload": self._to_jsonable(payload),
        }
        event_json = json.dumps(event, ensure_ascii=False)
        self._logger.info(event_json)
        if self.echo_to_console:
            # Mirror each structured event to stdout so progress is visible during runtime.
            print(event_json, file=sys.stdout, flush=True)

    def log_tool_call_start(self, tool_name: str, tool_input: dict[str, Any]) -> None:
        self.log_event("tool_call_start", tool_name=tool_name, tool_input=tool_input)

    def log_tool_call_end(self, tool_name: str, tool_output: str) -> None:
        self.log_event(
            "tool_call_end",
            tool_name=tool_name,
            tool_output=self._shorten(tool_output, limit=10000),
        )

    def log_tool_call_error(self, tool_name: str, error: str) -> None:
        self.log_event("tool_call_error", tool_name=tool_name, error=error)

    def log_rag_retrieval_item(
        self,
        *,
        result_index: int,
        chunk_index: Any,
        source: str,
        page: Any,
        score: float | None,
        text_preview_80: str,
    ) -> None:
        self.log_event(
            "rag_retrieval_item",
            result_index=result_index,
            chunk_index=chunk_index,
            source=source,
            page=page,
            score=score,
            text_preview_80=text_preview_80,
        )


class PenHealCallbackHandler(BaseCallbackHandler):
    """Capture model-level I/O events from LangChain callbacks."""

    def __init__(self, run_logger: RunLogger) -> None:
        self.run_logger = run_logger

    def on_chat_model_start(self, serialized: dict[str, Any], messages: list[list[Any]], **kwargs: Any) -> None:
        flattened = []
        for group in messages:
            for message in group:
                role = getattr(message, "type", "unknown")
                content = getattr(message, "content", "")
                flattened.append(
                    {
                        "role": str(role),
                        "content": RunLogger._shorten(str(content), limit=10000),
                    }
                )

        self.run_logger.log_event(
            "agent_model_input",
            model=serialized.get("name") or serialized,
            messages=flattened,
            callback_kwargs=kwargs,
        )

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        generations: list[dict[str, str]] = []
        for generation_group in getattr(response, "generations", []) or []:
            for generation in generation_group:
                text = getattr(generation, "text", "")
                if not text:
                    message = getattr(generation, "message", None)
                    text = str(getattr(message, "content", ""))
                generations.append({"text": RunLogger._shorten(str(text), limit=10000)})

        self.run_logger.log_event("agent_model_output", generations=generations, callback_kwargs=kwargs)

    def on_tool_start(self, serialized: dict[str, Any], input_str: str, **kwargs: Any) -> None:
        self.run_logger.log_event(
            "agent_tool_start",
            tool=serialized.get("name") or serialized,
            input=RunLogger._shorten(input_str, limit=10000),
            callback_kwargs=kwargs,
        )

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        self.run_logger.log_event(
            "agent_tool_end",
            output=RunLogger._shorten(str(output), limit=10000),
            callback_kwargs=kwargs,
        )
