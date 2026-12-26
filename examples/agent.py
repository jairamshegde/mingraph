"""An agent with two tools, printing each step. Run from the repo root:
    python -m examples.agent           # local model through Ollama
    python -m examples.agent openai    # needs OPENAI_API_KEY
"""
import sys

from dotenv import load_dotenv

from mingraph.agents import Agent, ConsoleLogger, TraceRecorder
from mingraph.llm import BaseLLM
from mingraph.providers import create_llm
from mingraph.tools import Tool, ToolRegistry

load_dotenv()

MODELS = {
    "openai": {"model": "gpt-6-luna", "reasoning_effort": "none"},
    "ollama": {"model": "qwen3.5:2b-q8_0"},
}


@Tool
def get_weather(city: str) -> str:
    """Get the current temperature for a city, in degrees Celsius."""
    return {"paris": "18°C", "tokyo": "24°C"}.get(city.lower(), "20°C")


@Tool
def to_fahrenheit(celsius: int) -> str:
    """Convert a temperature in degrees Celsius to degrees Fahrenheit."""
    return f"{round(celsius * 9 / 5 + 32)}°F"


def main(llm: BaseLLM) -> None:
    registry = ToolRegistry()
    registry.add(get_weather)
    registry.add(to_fahrenheit)
    agent = Agent(
        llm,
        registry,
        system_prompt="You are a travel assistant. Use the tools for temperatures and conversions.",
        observers=[ConsoleLogger(), TraceRecorder("trace.jsonl")],
    )
    agent.run({"question": "What's the temperature in Paris and in Tokyo, in Fahrenheit?"})


if __name__ == "__main__":
    provider = sys.argv[1] if len(sys.argv) > 1 else "ollama"
    if provider not in MODELS:
        raise ValueError(f"Unknown provider {provider!r}. Available providers: {', '.join(MODELS)}")
    main(create_llm(provider, **MODELS[provider]))
