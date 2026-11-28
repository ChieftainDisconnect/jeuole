# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Renders the markdown batch report and the running STRATEGY_CANDIDATES.md."""

from __future__ import annotations

from datetime import datetime, timezone

from research.engine.ranker import RankedCandidate
from research.engine.runner import RunResult
from research.stats.multiple_testing import bonferroni_alpha


def render_batch_report(batch_results: list[RunResult], total_tests: int, candidates: list[RankedCandidate]) -> str:
    lines: list[str] = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines.append(f"# Batch report - {now}")
    lines.append("")
    lines.append(f"This batch: {len(batch_results)} hypotheses tested. Cumulative ledger: {total_tests} tests ever run.")
    lines.append(
        f"Reference Bonferroni bar at this ledger size: p < {bonferroni_alpha(max(total_tests, 1)):.2e} "
        "(candidate status below uses Benjamini-Hochberg, which is less conservative but scales the same "
        "way - see research/stats/multiple_testing.py)."
    )
    lines.append("")

    verdict_counts: dict[str, int] = {}
    for r in batch_results:
        verdict_counts[r.verdict] = verdict_counts.get(r.verdict, 0) + 1
    lines.append("## This batch's verdicts")
    lines.append("")
    lines.append("| Verdict | Count |")
    lines.append("|---|---|")
    for verdict, cnt in sorted(verdict_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {verdict} | {cnt} |")
    lines.append("")

    provisional = [r for r in batch_results if r.verdict == "provisional_pass"]
    if provisional:
        lines.append("## This batch's provisional passes (raw gates only - NOT yet correction-checked)")
        lines.append("")
        lines.append("| Symbol | Family | Description | IS edge | OOS edge | Holdout edge | Holdout n |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in provisional:
            lines.append(
                f"| {r.spec.symbol} | {r.spec.family} | {r.spec.description} | "
                f"{r.in_sample.edge:+.4f} | {r.out_of_sample.edge:+.4f} | {r.holdout.edge:+.4f} | {r.holdout.n} |"
            )
        lines.append("")

    lines.append("## All-time candidates (survive cumulative multiple-testing correction on ALL three stages)")
    lines.append("")
    if not candidates:
        lines.append(
            "None yet. This is the expected, honest state until something clears the full gauntlet - "
            "see RESEARCH_FINDINGS.md for what's already been ruled out."
        )
    else:
        lines.append("| Rank | Symbol | Family | Description | Holdout edge | Holdout CI lower | Holdout n |")
        lines.append("|---|---|---|---|---|---|---|")
        for i, c in enumerate(candidates, 1):
            lines.append(f"| {i} | {c.symbol} | {c.family} | {c.description} | {c.ho_edge:+.4f} | {c.ho_ci_lower:+.4f} | {c.ho_n} |")
    lines.append("")

    return "\n".join(lines)


def render_candidates_doc(candidates: list[RankedCandidate]) -> str:
    lines: list[str] = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines.append("# Strategy Candidates")
    lines.append("")
    lines.append(f"Auto-regenerated {now}. Only hypotheses that passed in-sample, out-of-sample, AND holdout")
    lines.append("validation, with a positive bootstrap CI lower bound at every stage, AND survived cumulative")
    lines.append("Benjamini-Hochberg correction across the full ledger at every stage, appear here.")
    lines.append("")
    if not candidates:
        lines.append("No candidates yet.")
        return "\n".join(lines)

    for i, c in enumerate(candidates, 1):
        lines.append(f"## {i}. {c.symbol} - {c.description}")
        lines.append("")
        lines.append(f"- Family: `{c.family}`")
        lines.append(f"- Contract type: `{c.contract_type}`")
        lines.append(f"- Params: `{c.params_json}`")
        lines.append(f"- Signature: `{c.signature}`")
        lines.append(f"- In-sample: edge {c.is_edge:+.4f}, n={c.is_n}, p={c.is_p:.2e}")
        lines.append(f"- Out-of-sample: edge {c.oos_edge:+.4f}, n={c.oos_n}, p={c.oos_p:.2e}")
        lines.append(f"- Holdout: edge {c.ho_edge:+.4f}, n={c.ho_n}, p={c.ho_p:.2e}, CI lower={c.ho_ci_lower:+.4f}")
        lines.append("")

    return "\n".join(lines)
