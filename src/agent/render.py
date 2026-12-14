"""Render a verified MarketBrief into clean, client-ready Markdown."""

from __future__ import annotations

from src.schemas import MarketBrief


def _fmt_money(amount: float | None, currency: str) -> str:
    if amount is None:
        return "N/A"
    return f"{currency} {amount:,.0f}"


def render_brief_markdown(brief: MarketBrief) -> str:
    """Format a MarketBrief as Markdown with all standard hiring-brief sections."""
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
    ]
    meta_parts = [f"**Country:** `{brief.country_code.upper()}`"]
    if brief.generated_at:
        meta_parts.append(f"**Generated:** {brief.generated_at}")
    lines.append(" | ".join(meta_parts))
    if brief.run_notes.active_filters:
        flt = ", ".join(f"{k}={v}" for k, v in brief.run_notes.active_filters.items())
        lines.append(f"**Active Filters:** {flt}")
    relax = (brief.metrics.filter_relaxation if brief.metrics is not None else None) or brief.run_notes.filter_relaxation
    if relax is not None:
        changes_str = "; ".join(relax.changes)
        lines.extend(
            [
                "",
                (
                    f"> **Narrow Filter Fallback Applied:** {relax.reason} "
                    f"Expanded: {changes_str} → **{relax.expanded_match_count} postings analyzed**."
                ),
            ]
        )
    lines.append("")

    # Summary
    lines.extend(["## Summary", "", brief.summary or "_No summary provided._", ""])

    # Hiring Outlook
    lines.extend(
        [
            "## Hiring Outlook",
            "",
            f"**{brief.hiring_outlook.label}** — {brief.hiring_outlook.reason}",
            "",
        ]
    )

    # Recommendations
    rec = brief.recommendations
    lines.extend(
        [
            "## Recommendations",
            "",
            f"- **Suggested Title:** {rec.suggested_title or brief.role}",
            f"- **Salary Band:** {rec.salary_band or 'Insufficient disclosed salary data'}",
            f"- **Top Skills to Lead:** {', '.join(rec.top_skills_to_lead) or 'N/A'}",
            f"- **Ad Strategy:** {rec.ad_strategy_note or 'N/A'}",
            "",
        ]
    )

    # Evidence-Backed Insights table
    lines.extend(["## Evidence-Backed Insights", ""])
    if brief.insights:
        lines.extend(
            [
                "| Category | Insight | Confidence | Supporting Postings |",
                "| --- | --- | --- | ---: |",
            ]
        )
        for ins in brief.insights:
            statement = ins.statement.replace("|", "\\|")
            lines.append(
                f"| {ins.category} | {statement} | {ins.confidence} | {ins.supporting_postings_count} |"
            )
    else:
        lines.append("_No insights available._")
    lines.append("")

    # Compensation & Demand Snapshot
    lines.extend(["## Compensation & Demand Snapshot", ""])
    metrics = brief.metrics
    if metrics is not None:
        comp = metrics.compensation
        lines.extend(
            [
                f"- **Indexed Market Count:** {metrics.indexed_market_count:,}",
                f"- **Total Fetched / Relevant Analyzed:** {metrics.total_fetched:,} / {metrics.relevant_postings:,}",
                f"- **Freshness:** {metrics.posted_last_7d} in last 7 days ({metrics.freshness_7d_pct:.1f}%), {metrics.posted_last_30d} in last 30 days",
                f"- **Unique Employers:** {metrics.unique_employers}",
                f"- **Salary Disclosure Rate:** {comp.disclosure_rate_pct:.1f}% ({comp.disclosed_count} disclosed, {comp.predicted_excluded_count} predicted excluded)",
                f"- **Median ({comp.currency}, {comp.period}):** {_fmt_money(comp.median, comp.currency)}",
                f"- **25th–75th Percentile:** {_fmt_money(comp.p25, comp.currency)} – {_fmt_money(comp.p75, comp.currency)}",
                f"- **Range (Min–Max):** {_fmt_money(comp.min_val, comp.currency)} – {_fmt_money(comp.max_val, comp.currency)}",
            ]
        )
        if comp.outliers_removed:
            lines.append(f"- **Outliers Removed (Tukey IQR):** {comp.outliers_removed}")
        if metrics.top_employers:
            emp_str = ", ".join(f"{e.name} ({e.count})" for e in metrics.top_employers[:5])
            lines.append(f"- **Top Employers:** {emp_str}")
        for note in comp.notes:
            lines.append(f"- _Note:_ {note}")
        if comp.external_benchmark_summary:
            lines.append(f"- **External Pay Reference (Directional):** {comp.external_benchmark_summary}")
            if comp.external_benchmark_sources:
                src_links = ", ".join(
                    f"[{url.split('/')[2] if '://' in url else url}]({url})"
                    for url in comp.external_benchmark_sources[:4]
                )
                lines.append(f"- **Pay Reference Sources:** {src_links}")
    else:
        lines.append("_Detailed quantitative metrics unavailable._")
    lines.append("")

    # Top Skills
    lines.extend(["## Top Skills", ""])
    if metrics is not None and metrics.top_skills:
        lines.extend(
            [
                "| Skill | Postings | Share |",
                "| --- | ---: | ---: |",
            ]
        )
        for skill in metrics.top_skills:
            lines.append(f"| {skill.name} | {skill.count} | {skill.pct:.1f}% |")
    else:
        lines.append("_No skill data extracted._")
    lines.append("")

    # Company Type Breakdown
    if metrics is not None and metrics.company_type_breakdown:
        lines.extend(
            [
                "## Company Type Breakdown",
                "",
                "| Company Type | Postings | Share |",
                "| --- | ---: | ---: |",
            ]
        )
        for cat in metrics.company_type_breakdown:
            lines.append(f"| {cat.name.title()} | {cat.count} | {cat.pct:.1f}% |")
        lines.append("")

    # Run Notes
    notes = brief.run_notes
    lines.extend(
        [
            "## Run Notes",
            "",
            f"- **Indexed / Fetched / Analyzed:** {notes.indexed_market_count:,} / {notes.total_fetched:,} / {notes.postings_analyzed:,}",
            f"- **Broaden Retries Used:** {notes.retries_used}",
            f"- **Predicted Salaries Excluded:** {notes.predicted_salaries_excluded}",
        ]
    )
    if notes.questions_asked:
        lines.append(f"- **Clarifying Questions:** {'; '.join(notes.questions_asked)}")
    if notes.answers_given:
        lines.append(f"- **Answers Provided:** {'; '.join(notes.answers_given)}")
    if notes.assumptions:
        lines.append("- **Assumptions:**")
        for a in notes.assumptions:
            lines.append(f"  - {a}")
    if notes.warnings:
        lines.append("- **Warnings:**")
        for w in notes.warnings:
            lines.append(f"  - {w}")
    if notes.token_usage:
        tok_str = ", ".join(f"{k}={v:,}" for k, v in notes.token_usage.items())
        lines.append(f"- **Token Usage:** {tok_str}")
    if notes.node_latencies_ms:
        total_ms = sum(notes.node_latencies_ms.values())
        lines.append(f"- **Total Duration:** {total_ms / 1000.0:.2f}s ({total_ms:,.0f} ms)")
    if notes.estimated_cost_usd > 0:
        lines.append(f"- **Estimated Cost:** ${notes.estimated_cost_usd:.4f} USD")
    lines.append("")

    return "\n".join(lines)
