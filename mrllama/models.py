from collections.abc import Callable, Sequence
import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import openrouter
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils import from_env, secret_from_env
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI
from langchain_openrouter.chat_models import _convert_dict_to_message, _convert_message_to_dict
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from .config import LLMConfig


def _looks_like_openrouter(base_url: str) -> bool:
    normalized = base_url.strip().lower()
    return "openrouter" in normalized


def _openrouter_reasoning_config(model_name: str) -> dict[str, Any] | None:
    normalized = model_name.strip().lower()
    if "deepseek" in normalized:
        return {"enabled": True, "effort": "high", "summary": "auto"}
    if "openai" in normalized:
        return {"enabled": True, "effort": "max", "summary": "auto"}
    if "google" in normalized:
        return None
    return None


def _message_reasoning_fields(message: BaseMessage) -> dict[str, Any]:
    additional_kwargs = dict(getattr(message, "additional_kwargs", {}) or {})
    response_metadata = dict(getattr(message, "response_metadata", {}) or {})

    reasoning_content = (
        additional_kwargs.get("reasoning_content")
        or additional_kwargs.get("reasoning")
        or response_metadata.get("reasoning_content")
        or response_metadata.get("reasoning")
    )
    reasoning_details = (
        additional_kwargs.get("reasoning_details")
        or response_metadata.get("reasoning_details")
    )

    fields: dict[str, Any] = {}
    if reasoning_content:
        fields["reasoning_content"] = reasoning_content
    if reasoning_details:
        fields["reasoning_details"] = reasoning_details
    return fields


class PenHealOpenRouterModel(BaseChatModel):
    """Direct OpenRouter chat-completions client for PenHeal.

    This adapter talks to OpenRouter's current chat-completions endpoint
    directly so updated request fields such as `reasoning`, `provider`, and
    `plugins` can be passed through without depending on the higher-level
    provider integration.
    """

    client: Any = Field(default=None, exclude=True)

    openrouter_api_key: SecretStr | None = Field(
        alias="api_key",
        default_factory=secret_from_env("OPENROUTER_API_KEY", default=None),
    )
    openrouter_api_base: str | None = Field(
        default_factory=from_env("OPENROUTER_API_BASE", default="https://openrouter.ai/api/v1"),
        alias="base_url",
    )
    app_url: str | None = Field(default_factory=from_env("OPENROUTER_APP_URL", default=None))
    app_title: str | None = Field(default_factory=from_env("OPENROUTER_APP_TITLE", default="PenHeal"))
    app_categories: list[str] | None = Field(default=None)
    request_timeout: int | None = Field(default=180, alias="timeout")
    max_retries: int = Field(default=3)

    model_name: str = Field(alias="model")
    temperature: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    stop: list[str] | str | None = Field(default=None, alias="stop_sequences")
    n: int = Field(default=1, ge=1)
    streaming: bool = False
    stream_usage: bool = True
    model_kwargs: dict[str, Any] = Field(default_factory=dict)

    reasoning: dict[str, Any] | None = None
    openrouter_provider: dict[str, Any] | None = None
    route: str | None = None
    plugins: list[dict[str, Any]] | None = None
    session_id: str | None = Field(default_factory=from_env("OPENROUTER_SESSION_ID", default=None))
    trace: dict[str, Any] | None = None

    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="after")
    def validate_environment(self) -> Any:
        if not (self.openrouter_api_key and self.openrouter_api_key.get_secret_value()):
            raise ValueError("OPENROUTER_API_KEY must be set.")
        if self.n > 1 and self.streaming:
            raise ValueError("n must be 1 when streaming.")

        if self.client is None:
            self.client = openrouter.OpenRouter(
                api_key=self.openrouter_api_key.get_secret_value(),
                server_url=self.openrouter_api_base,
                http_referer=self.app_url,
                x_open_router_title=self.app_title,
                x_open_router_categories=",".join(self.app_categories) if self.app_categories else None,
                timeout_ms=self.request_timeout * 1000 if self.request_timeout is not None else None,
            )

        return self

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "base_url": self.openrouter_api_base,
            "reasoning": self.reasoning,
        }

    @property
    def _llm_type(self) -> str:
        return "penheal-openrouter"

    def _default_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            **self.model_kwargs,
        }
        if self.temperature is not None:
            params["temperature"] = self.temperature
        if self.max_tokens is not None:
            params["max_tokens"] = self.max_tokens
        if self.max_completion_tokens is not None:
            params["max_completion_tokens"] = self.max_completion_tokens
        if self.top_p is not None:
            params["top_p"] = self.top_p
        if self.frequency_penalty is not None:
            params["frequency_penalty"] = self.frequency_penalty
        if self.presence_penalty is not None:
            params["presence_penalty"] = self.presence_penalty
        if self.seed is not None:
            params["seed"] = self.seed
        if self.n > 1:
            params["n"] = self.n
        if self.stop is not None:
            params["stop"] = self.stop
        if self.reasoning is not None:
            params["reasoning"] = self.reasoning
        if self.openrouter_provider is not None:
            params["provider"] = self.openrouter_provider
        if self.route is not None:
            params["route"] = self.route
        if self.plugins is not None:
            params["plugins"] = self.plugins
        if self.session_id:
            params["session_id"] = self.session_id
        if self.trace is not None:
            params["trace"] = self.trace
        return params

    def _request_payload(self, messages: list[BaseMessage], stop: list[str] | None, **kwargs: Any) -> dict[str, Any]:
        payload = self._default_params()
        payload["messages"] = []
        for message in messages:
            message_dict = _convert_message_to_dict(message)
            if isinstance(message, AIMessage):
                message_dict.update(_message_reasoning_fields(message))
                message_dict.pop("reasoning", None)
            payload["messages"].append(message_dict)
        if stop is not None:
            payload["stop"] = stop
        for key, value in kwargs.items():
            if key == "ls_structured_output_format":
                continue
            if value is not None:
                payload[key] = value
        return payload

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.openrouter_api_base is None:
            raise ValueError("OpenRouter base URL is missing.")
        if self.openrouter_api_key is None:
            raise ValueError("OPENROUTER_API_KEY must be set.")

        url = self.openrouter_api_base.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        if self.app_url:
            headers["HTTP-Referer"] = self.app_url
        if self.app_title:
            headers["X-OpenRouter-Title"] = self.app_title
        if self.app_categories:
            headers["X-OpenRouter-Categories"] = ",".join(self.app_categories)

        request = Request(
            url=url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.request_timeout) as response:
                response_text = response.read().decode("utf-8")
                return json.loads(response_text)
        except HTTPError as error:
            error_text = error.read().decode("utf-8", errors="replace")
            try:
                return json.loads(error_text)
            except json.JSONDecodeError:
                return {
                    "error": {
                        "message": error_text,
                        "code": error.code,
                    }
                }
        except URLError as error:
            raise ValueError(f"OpenRouter request failed: {error}") from error

    def _response_to_chat_result(self, response: dict[str, Any]) -> ChatResult:
        if error := response.get("error"):
            raise ValueError(f"OpenRouter API returned an error: {error}")

        choices = response.get("choices") or []
        if not choices:
            raise ValueError("OpenRouter response did not contain any choices.")

        choice = choices[0]
        message_payload = choice.get("message") or {}
        message = _convert_dict_to_message(message_payload)
        additional_kwargs = dict(getattr(message, "additional_kwargs", {}) or {})
        reasoning_content = message_payload.get("reasoning") or message_payload.get("reasoning_content")
        if reasoning_content:
            additional_kwargs["reasoning_content"] = reasoning_content
        reasoning_details = message_payload.get("reasoning_details") or response.get("reasoning_details")
        if reasoning_details:
            additional_kwargs["reasoning_details"] = reasoning_details
        message.additional_kwargs = additional_kwargs
        response_metadata = dict(getattr(message, "response_metadata", {}) or {})
        response_metadata.update({"model_provider": "openrouter"})
        if reasoning_content:
            response_metadata["reasoning_content"] = reasoning_content
        if reasoning_details:
            response_metadata["reasoning_details"] = reasoning_details
        if response.get("model"):
            response_metadata["model"] = response.get("model")
        if choice.get("finish_reason") is not None:
            response_metadata["finish_reason"] = choice.get("finish_reason")
        if choice.get("native_finish_reason") is not None:
            response_metadata["native_finish_reason"] = choice.get("native_finish_reason")
        if usage := response.get("usage"):
            response_metadata["usage"] = usage
            if "completion_tokens_details" in usage:
                response_metadata["completion_tokens_details"] = usage["completion_tokens_details"]
            if "prompt_tokens_details" in usage:
                response_metadata["prompt_tokens_details"] = usage["prompt_tokens_details"]
        if response.get("cost") is not None:
            response_metadata["cost"] = response.get("cost")
        if response.get("cost_details") is not None:
            response_metadata["cost_details"] = response.get("cost_details")
        if response.get("server_tool_use") is not None:
            response_metadata["server_tool_use"] = response.get("server_tool_use")

        message.response_metadata = response_metadata
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=message,
                    generation_info={
                        "finish_reason": response_metadata.get("finish_reason"),
                        "native_finish_reason": response_metadata.get("native_finish_reason"),
                        "model": response_metadata.get("model"),
                    },
                )
            ]
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        payload = self._request_payload(messages, stop=stop, **kwargs)
        response = self._request(payload)
        return self._response_to_chat_result(response)

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type[BaseModel] | Callable | BaseTool],
        *,
        tool_choice: dict | str | bool | None = None,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        formatted_tools = [convert_to_openai_tool(tool, strict=strict) for tool in tools]
        if tool_choice is not None and tool_choice:
            if tool_choice == "any":
                tool_choice = "required"
            if isinstance(tool_choice, str) and tool_choice not in ("auto", "none", "required"):
                tool_choice = {"type": "function", "function": {"name": tool_choice}}
            if isinstance(tool_choice, bool):
                if len(tools) > 1:
                    raise ValueError(
                        "tool_choice can only be True when there is one tool. Received "
                        f"{len(tools)} tools."
                    )
                tool_name = formatted_tools[0]["function"]["name"]
                tool_choice = {"type": "function", "function": {"name": tool_name}}
            kwargs["tool_choice"] = tool_choice
        return super().bind(tools=formatted_tools, **kwargs)


def build_chat_model(config: LLMConfig, callbacks: list | None = None) -> BaseChatModel:
    """Build a chat model for OpenAI-compatible servers.

    OpenRouter-backed models use a custom OpenRouter chat model that talks to
    the current OpenRouter chat-completions API directly. Other OpenAI-
    compatible servers continue to use `ChatOpenAI`.
    """
    if _looks_like_openrouter(config.base_url):
        return PenHealOpenRouterModel(
            model=config.model,
            base_url=config.base_url,
            api_key=SecretStr(config.api_key),
            temperature=config.temperature,
            timeout=config.timeout_seconds,
            app_title="PenHeal",
            reasoning=_openrouter_reasoning_config(config.model),
            callbacks=callbacks,
        )

    return ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=SecretStr(config.api_key),
        temperature=config.temperature,
        timeout=config.timeout_seconds,
        callbacks=callbacks,
    )
