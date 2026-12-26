import json
import uuid
from collections.abc import Sequence

from anthropic import Anthropic
from ollama import Client as OllamaClient
from openai import OpenAI

from mingraph.llm import BaseLLM, LLMResponse
from mingraph.messages import AssistantMessage, Message, ToolCall, ToolMessage
from mingraph.retrievers import Embeddings
from mingraph.tools import Tool


class OpenAILLM(BaseLLM):
    """OpenAI adapter for BaseLLM, backed by the Chat Completions API.
    reasoning_effort is OpenAI's own setting ("minimal" to "high"); None leaves the model's default.
    Chat Completions reports how many tokens went to reasoning, never the reasoning text.
    """

    _STOP_REASONS = {"stop": "stop", "length": "length", "tool_calls": "tool_call"}

    def __init__(self, model: str, api_key: str | None = None, reasoning_effort: str | None = None):
        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._reasoning_effort = reasoning_effort

    def generate(self, messages: list[Message], tools: Sequence[Tool] = ()) -> LLMResponse:
        request = {"model": self._model, "messages": [_openai_message(m) for m in messages]}
        if tools:
            request["tools"] = [_function_tool(t) for t in tools]
        if self._reasoning_effort is not None:
            request["reasoning_effort"] = self._reasoning_effort
        response = self._client.chat.completions.create(**request)
        choice = response.choices[0]
        usage = response.usage
        # Arguments arrive as a JSON string, not a dict.
        tool_calls = [
            ToolCall(c.function.name, json.loads(c.function.arguments), c.id)
            for c in choice.message.tool_calls or []
        ]
        return LLMResponse(
            message=AssistantMessage(choice.message.content or "", tool_calls=tool_calls),
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
            stop_reason=self._STOP_REASONS.get(choice.finish_reason, "other"),
            reasoning_tokens=usage.completion_tokens_details.reasoning_tokens
            if usage and usage.completion_tokens_details else None,
        )


class OllamaLLM(BaseLLM):
    """Local-model adapter for BaseLLM, backed by a running Ollama server.
    think is Ollama's own setting (True, False, or a level like "high"); None leaves the model's default.
    Ollama returns the thinking text but no separate count for it.
    """

    _STOP_REASONS = {"stop": "stop", "length": "length"}

    def __init__(self, model: str, host: str = "http://localhost:11434", think: bool | str | None = None):
        self._client = OllamaClient(host=host)
        self._model = model
        self._think = think

    def generate(self, messages: list[Message], tools: Sequence[Tool] = ()) -> LLMResponse:
        request = {"model": self._model, "messages": _ollama_messages(messages)}
        if tools:
            request["tools"] = [_function_tool(t) for t in tools]
        if self._think is not None:
            request["think"] = self._think
        response = self._client.chat(**request)
        # Ollama's tool calls carry no id, so we stamp one; it must be unique across the conversation.
        tool_calls = [
            ToolCall(c.function.name, c.function.arguments, f"call_{uuid.uuid4().hex}")
            for c in response.message.tool_calls or []
        ]
        # done_reason stays "stop" even when the reply is a tool call, so the reply itself decides.
        stop_reason = "tool_call" if tool_calls else self._STOP_REASONS.get(response.done_reason, "other")
        return LLMResponse(
            message=AssistantMessage(response.message.content or "", tool_calls=tool_calls),
            input_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
            stop_reason=stop_reason,
            reasoning=response.message.thinking or None,
        )


class AnthropicLLM(BaseLLM):
    """Anthropic adapter for BaseLLM, backed by the Messages API."""

    _STOP_REASONS = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "model_context_window_exceeded": "length",
    }

    def __init__(self, model: str, api_key: str | None = None, max_tokens: int = 1024):
        self._client = Anthropic(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens

    def generate(self, messages: list[Message], tools: Sequence[Tool] = ()) -> LLMResponse:
        _reject_tool_lines(messages, tools)
        # The Messages API has no "system" role; system prompts go in the top-level `system` param.
        request = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in messages if m.role != "system"],
        }
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        if system:
            request["system"] = system
        response = self._client.messages.create(**request)
        return LLMResponse(
            message=AssistantMessage("".join(b.text for b in response.content if b.type == "text")),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            stop_reason=self._STOP_REASONS.get(response.stop_reason, "other"),
        )


class OllamaEmbedder(Embeddings):
    """Local embedding adapter, backed by a running Ollama server.
    query_prefix goes in front of queries only, for models that want an instruction there (e.g. Qwen3-Embedding).
    """

    def __init__(self, model: str, dimensions: int | None = None, query_prefix: str = "",
                 host: str = "http://localhost:11434"):
        self._client = OllamaClient(host=host)
        self._model = model
        self._dimensions = dimensions
        self._query_prefix = query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._query_prefix + text])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embed(model=self._model, input=texts, dimensions=self._dimensions)
        return [list(vector) for vector in response.embeddings]


def _function_tool(tool: Tool) -> dict:
    """The menu entry shape shared by OpenAI and Ollama."""
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters},
    }


def _openai_message(m: Message) -> dict:
    if isinstance(m, ToolMessage):
        return {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content}
    if isinstance(m, AssistantMessage) and m.tool_calls:
        return {
            "role": "assistant",
            "content": m.content,
            "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(dict(c.args))}}
                for c in m.tool_calls
            ],
        }
    return {"role": m.role, "content": m.content}


def _ollama_messages(messages: list[Message]) -> list[dict]:
    """Ollama answers a tool call by name, not by id, so the name comes from the call the id points to."""
    names = {c.id: c.name for m in messages if isinstance(m, AssistantMessage) for c in m.tool_calls}
    translated = []
    for m in messages:
        if isinstance(m, ToolMessage):
            translated.append({"role": "tool", "tool_name": names[m.tool_call_id], "content": m.content})
        elif isinstance(m, AssistantMessage) and m.tool_calls:
            translated.append({
                "role": "assistant",
                "content": m.content,
                "tool_calls": [
                    {"type": "function", "function": {"name": c.name, "arguments": dict(c.args)}}
                    for c in m.tool_calls
                ],
            })
        else:
            translated.append({"role": m.role, "content": m.content})
    return translated


def _reject_tool_lines(messages: list[Message], tools: Sequence[Tool]) -> None:
    if tools:
        raise NotImplementedError("tools aren't translated for this provider yet")
    for m in messages:
        if isinstance(m, ToolMessage) or (isinstance(m, AssistantMessage) and m.tool_calls):
            raise NotImplementedError("tool calls and results aren't translated for providers yet")


def create_llm(provider: str, model: str, **settings) -> BaseLLM:
    llm_providers = {"openai": OpenAILLM, "ollama": OllamaLLM, "anthropic": AnthropicLLM}
    if provider not in llm_providers:
        raise ValueError(f"Unknown provider {provider!r}. Available providers: {', '.join(llm_providers)}")
    return llm_providers[provider](model, **settings)
