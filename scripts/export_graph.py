"""Export the Talent Market Scout LangGraph topology as Mermaid markdown."""

from __future__ import annotations

from typing import Any

from src.agent.graph import create_graph


class _DummyLLM:
    """Placeholder LLM so the graph compiles without API keys."""

    def with_structured_output(self, *_args: Any, **_kwargs: Any) -> _DummyLLM:
        return self

    def bind_tools(self, *_args: Any, **_kwargs: Any) -> _DummyLLM:
        return self


def main() -> None:
    graph = create_graph(llm_primary=_DummyLLM(), llm_fallback=_DummyLLM())
    print(graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
