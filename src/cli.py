"""Interactive CLI for Talent Market Scout using argparse and rich."""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.agent.graph import create_graph
from src.agent.nodes import estimate_cost_usd
from src.agent.state import Context
from src.config import get_settings
from src.persistence import configure_windows_event_loop_for_postgres, open_persistence
from src.schemas import SearchFilters


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Run Talent Market Scout to produce a grounded hiring market brief.",
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Hiring request (prompted interactively if omitted).",
    )
    parser.add_argument("--user-id", default="default", help="User ID for preference memory.")
    parser.add_argument(
        "--approve-plan",
        action="store_true",
        help="Pause for interactive search-plan approval before fetching postings.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write brief.json, brief.md, and run_log.json.",
    )
    parser.add_argument(
        "--experience",
        default="any",
        choices=["any", "entry", "mid", "senior", "lead_staff"],
        help="Target experience level preset.",
    )
    parser.add_argument("--min-exp", type=int, default=None, help="Minimum years of experience (0-30).")
    parser.add_argument("--max-exp", type=int, default=None, help="Maximum years of experience (0-30).")
    parser.add_argument(
        "--employment",
        default="any",
        choices=["any", "full_time", "contract", "part_time", "internship"],
        help="Employment type filter.",
    )
    parser.add_argument(
        "--work-mode",
        default="any",
        choices=["any", "remote", "hybrid", "onsite"],
        help="Work mode filter.",
    )
    parser.add_argument(
        "--company-type",
        default="any",
        choices=["any", "product", "service", "startup", "enterprise", "staffing"],
        help="Company type filter.",
    )
    parser.add_argument("--days", type=int, default=30, help="Maximum posting age in days (1-90).")
    parser.add_argument("--salary-min", type=float, default=None, help="Minimum annual salary.")
    parser.add_argument("--salary-max", type=float, default=None, help="Maximum annual salary.")
    parser.add_argument("--currency", default=None, help="Reporting currency override (e.g. INR, USD).")
    parser.add_argument(
        "--thread-id",
        default=None,
        help="Optional LangGraph thread ID for checkpoint resuming.",
    )
    return parser


def _prompt_interrupt_response(console: Console, payload: Any) -> Any:
    """Prompt the user interactively for a clarify or approve_plan interrupt."""
    if not isinstance(payload, dict):
        console.print(Panel(str(payload), title="Action Required"))
        return input("Your response: ").strip()

    kind = payload.get("type")
    if kind == "clarify":
        questions = payload.get("questions") or []
        body = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
        console.print(Panel(body or "Please clarify your hiring request.", title="Clarification"))
        if len(questions) <= 1:
            return input("Answer (or press Enter to use defaults): ").strip()
        answers: dict[str, str] = {}
        for i, q in enumerate(questions):
            answers[f"q{i + 1}"] = input(f"{i + 1}. {q}\n> ").strip()
        return answers

    if kind == "approve_plan":
        plan = payload.get("search_plan") or {}
        console.print(
            Panel(
                json.dumps(plan, indent=2),
                title="Approve Search Plan",
                subtitle="Press Enter to approve, or enter JSON overrides",
            )
        )
        raw = input("Approve / JSON edits: ").strip()
        if not raw:
            return {"approved": True}
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"approved": True}
        except json.JSONDecodeError:
            return {"approved": True}

    console.print(Panel(json.dumps(payload, indent=2), title="Action Required"))
    return input("Your response: ").strip()


def _save_outputs(out_dir: Path, state: dict[str, Any], thread_id: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    brief = state.get("brief")
    brief_md = state.get("brief_markdown") or ""
    if brief is not None:
        (out_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    if brief_md:
        (out_dir / "brief.md").write_text(brief_md, encoding="utf-8")
    run_log = {
        "thread_id": thread_id,
        "role": state.get("role"),
        "location": state.get("location"),
        "country_code": state.get("country_code"),
        "retry_count": state.get("retry_count", 0),
        "indexed_market_count": state.get("indexed_market_count", 0),
        "fetched_count": len(state.get("raw_postings") or []),
        "run_notes": state.get("run_notes") or [],
        "token_usage": state.get("token_usage") or {},
        "node_latencies_ms": state.get("node_latencies_ms") or {},
    }
    (out_dir / "run_log.json").write_text(json.dumps(run_log, indent=2), encoding="utf-8")


def _print_telemetry(console: Console, backend: str, state: dict[str, Any]) -> None:
    """Print a concise per-node latency, token, and estimated cost summary."""
    latencies: dict[str, float] = state.get("node_latencies_ms") or {}
    usage: dict[str, int] = state.get("token_usage") or {}
    brief = state.get("brief")
    cost = (
        brief.run_notes.estimated_cost_usd
        if brief is not None and getattr(brief, "run_notes", None) is not None
        else estimate_cost_usd(usage, model=get_settings().primary_model)
    )

    table = Table(title=f"Run Telemetry ({backend})", show_header=True, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")

    total_ms = sum(float(v) for v in latencies.values())
    for node_name, ms in latencies.items():
        table.add_row(f"Node: {node_name}", f"{ms:,.1f} ms")
    if latencies:
        table.add_row("Total Duration", f"{total_ms:,.1f} ms")
    if usage:
        table.add_row("Input Tokens", f"{usage.get('input_tokens', 0):,}")
        if usage.get("cache_read_tokens"):
            table.add_row("Cache Read Tokens", f"{usage['cache_read_tokens']:,}")
        table.add_row("Output Tokens", f"{usage.get('output_tokens', 0):,}")
        table.add_row("Total Tokens", f"{usage.get('total_tokens', 0):,}")
    table.add_row("Estimated Cost (USD)", f"${cost:.6f}")
    console.print(table)


async def _run_cli(args: argparse.Namespace) -> int:
    console = Console()
    query = (args.query or "").strip()
    if not query:
        query = input("Enter hiring request: ").strip()
    if not query:
        console.print("[red]No hiring request provided.[/red]")
        return 1

    settings = get_settings()
    thread_id = args.thread_id or f"cli-{uuid.uuid4().hex[:8]}"
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    context = Context(user_id=args.user_id, require_plan_approval=bool(args.approve_plan))

    filters = SearchFilters(
        experience_level=args.experience,
        min_experience_years=args.min_exp,
        max_experience_years=args.max_exp,
        employment_type=args.employment,
        work_mode=args.work_mode,
        company_type=args.company_type,
        max_days_old=args.days,
        salary_min=args.salary_min,
        salary_max=args.salary_max,
        currency=args.currency,
    )

    async with open_persistence(settings) as (backend, checkpointer, store):
        graph = create_graph(checkpointer=checkpointer, store=store)
        pending_input: Any = {"raw_request": query, "filters": filters}

        while True:
            result = await graph.ainvoke(pending_input, config=config, context=context)
            interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
            if not interrupts:
                break
            first = interrupts[0]
            payload = getattr(first, "value", first)
            response = _prompt_interrupt_response(console, payload)
            pending_input = Command(resume=response)

    brief_md = result.get("brief_markdown") if isinstance(result, dict) else None
    if brief_md:
        console.print(Markdown(brief_md))
    else:
        console.print("[yellow]Completed without generating a brief.[/yellow]")

    if isinstance(result, dict):
        _print_telemetry(console, backend, result)

    if args.out_dir is not None and isinstance(result, dict):
        _save_outputs(args.out_dir, result, thread_id)
        console.print(f"\n[green]Saved outputs to {args.out_dir}[/green]")

    return 0


def main() -> None:
    configure_windows_event_loop_for_postgres()
    parser = _build_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run_cli(args)))


if __name__ == "__main__":
    main()
