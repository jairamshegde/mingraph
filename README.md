# mingraph

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

mingraph is a small framework for LLM workflows and agents, written from scratch in
about 1,000 lines of Python. It covers what LangChain and LangGraph do underneath:
switching models, calling tools, chaining steps, retrieval and an agent loop. It's for
engineers who use those libraries and want to see how the parts work in code short
enough to read in one sitting. It's a learning project, not a production library.

## Architecture

![mingraph architecture: your code calls a pipeline or an agent, and both reach OpenAI, Anthropic or Ollama through one BaseLLM interface](docs/architecture.svg)

Blue marks the core, and yellow is anything outside the framework.

## Results

**Adding a unit to a tool's result took a small model from 0/8 to 6/8 correct answers.**
The question was "What's the temperature in Paris and in Tokyo, in Fahrenheit?"

| The weather tool returned | Correct answers |
|---|---|
| `"18"` | 0 of 8 |
| `"18°C"` | 6 of 8 |

Same agent and prompt, `qwen3.5:0.8b` on Ollama, 8 runs each. That's a small sample on
one very small model, so trust the direction more than the exact numbers.

**Memory choice trades tokens for recall.** One four-question chat on `gpt-4o-mini`, where
the last question needs a fact from the first:

| Memory | Input tokens, last call | Remembered? |
|---|---|---|
| `KeepAll` | 148 | Yes |
| `Summarise` | 97 | Yes |
| `LastN(1)` | 36 | No |

## Quick setup

You need Python 3.10+ and [Ollama](https://ollama.com/download) running.

```bash
git clone https://github.com/jairamshegde/mingraph.git && cd mingraph
pip install -r requirements.txt && ollama pull qwen3.5:2b-q8_0
python -m examples.agent
```

To use OpenAI instead, set `OPENAI_API_KEY`, skip the `ollama pull`, and run
`python -m examples.agent openai`. The local model is tiny and sometimes sends a blank
reply. The agent then asks it again, up to `max_steps` model calls in total.

[docs/usage.md](docs/usage.md) has examples for chat, tools, memory, pipelines and RAG.

## What I learned

- **Check the tool before blaming the model.** The small model kept reading 18°C as
  18°F. The trace showed my tool was returning a bare `18`, so the model had to guess.
- **When a tool fails, ask who can fix it.** Bad arguments go back to the model, which can
  correct them. Anything else stops the run. The cost is that one network blip ends it.
- **Trim memory by turns, not messages.** Cutting by message can separate a tool call from
  its result, and providers reject that. The cost is that one long turn can still be large.
- **Repeated code isn't always shared code.** All three providers set `self._model`, but each
  means a different company's model, so I left it out of the base class.

## The build, step by step

I built this in phases to learn object-oriented design on a problem I knew. Each phase has
its own branch and post.

| Phase | Design idea | Post |
|---|---|---|
| 0 | Start from the design problem | [Learning OOP through design questions](https://jairamhegde.in/writing/mingraph/phase-0-oop-finally-clicked/) |
| [1](https://github.com/jairamshegde/mingraph/tree/phase-1) | Abstraction, polymorphism | [Three LLM adapters](https://jairamhegde.in/writing/mingraph/phase-1-abstraction-and-polymorphism/) |
| [2](https://github.com/jairamshegde/mingraph/tree/phase-2) | Encapsulation | [A message that can't be wrong](https://jairamhegde.in/writing/mingraph/phase-2-encapsulation/) |
| [3](https://github.com/jairamshegde/mingraph/tree/phase-3) | Strategy, registry | [Tool calling](https://jairamhegde.in/writing/mingraph/phase-3-strategy-tools-registry/) |
| [4](https://github.com/jairamshegde/mingraph/tree/phase-4) | Template Method | [Short-term memory](https://jairamhegde.in/writing/mingraph/phase-4-short-term-memory/) |
| [5](https://github.com/jairamshegde/mingraph/tree/phase-5) | Composite, Decorator | [Pipelines of steps](https://jairamhegde.in/writing/mingraph/phase-5-composite-pattern-steps-llm-chains/) |
| [6](https://github.com/jairamshegde/mingraph/tree/phase-6) | Dependency injection | [RAG retrievers](https://jairamhegde.in/writing/mingraph/phase-6-di-and-rag/) |
| [7](https://github.com/jairamshegde/mingraph/tree/phase-7) | State, Observer | [The agent loop](https://jairamhegde.in/writing/mingraph/phase-7-state-pattern-and-agent-loop/) |

Next: permission checks, so the agent asks before it runs a risky tool.

## License

[MIT](LICENSE)
