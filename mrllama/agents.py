from __future__ import annotations

from typing import Any, cast

from deepagents import CompiledSubAgent, SubAgent, create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel

from .prompts import EXECUTOR_PROMPT, MAIN_SYSTEM_PROMPT, PLANNER_PROMPT, SUMMARIZER_PROMPT


def build_penheal_agent(model: BaseChatModel, tools: list[Any], debug: bool = False, system_prompt: str | None = None) -> Any:
    subagents = cast(
        list[SubAgent],
        [
        {
            "name": "planner",
            "description": "Builds and updates layered attack plans for exploitation tasks.",
            "system_prompt": PLANNER_PROMPT,
            "tools": tools,
        },
        {
            "name": "executor",
            "description": "Executes scanner and exploitation commands and records outcomes.",
            "system_prompt": EXECUTOR_PROMPT,
            "tools": tools,
        },
        {
            "name": "summarizer",
            "description": "Summarizes execution results and records vulnerabilities.",
            "system_prompt": SUMMARIZER_PROMPT,
            "tools": tools,
        },
        ],
    )

    return create_deep_agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt or MAIN_SYSTEM_PROMPT,
        subagents=cast(list[SubAgent | CompiledSubAgent], subagents),
        debug=debug,
    )
