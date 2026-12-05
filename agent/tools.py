"""Tools the assistant may call, all backed by DriftGuard's deterministic engine.

The rule that makes the assistant trustworthy: **the model never computes a
figure.** It asks these tools, which call the same :func:`run_analysis` the
dashboard uses, and it narrates what they return. Every tool is read-only.
``run_what_if`` re-runs the analysis on a modified copy of the inputs; it
never touches the session's data, so nothing a model does through a tool can
change the project. Changing the project takes a human click.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from driftguard.cocomo import EFFORT_MULTIPLIERS, SCALE_FACTORS, CocomoDrivers, SizeConversion
from driftguard.config import CLASSES
from driftguard.pipeline import AnalysisResult, AnalysisSettings, run_analysis

from .guard import redact
from .providers import ToolSpec

MAX_TEXT = 600  # characters of ticket or requirement text sent per item


class ToolError(ValueError):
    """Bad tool input. Reported back to the model so it can correct itself."""


@dataclass
class AgentContext:
    """Everything the tools need: the inputs and the current analysis."""

    baseline: pd.DataFrame
    tickets: pd.DataFrame
    settings: AnalysisSettings
    result: AnalysisResult
    overrides: dict[str, str] = field(default_factory=dict)
    size_overrides: dict[str, float] = field(default_factory=dict)
    training_data: pd.DataFrame | None = None
    project_name: str = "DriftGuard analysis"
    redact_text: bool = True

    def clean(self, text: Any, limit: int = MAX_TEXT) -> str:
        value = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
        value = redact(value) if self.redact_text else value
        return value if len(value) <= limit else value[: limit - 1] + "…"


# --------------------------------------------------------------------------
# Summaries (deterministic, rounded, ready to quote)
# --------------------------------------------------------------------------
def _r(value: float, digits: int = 1) -> float:
    return round(float(value), digits)


def summarise(result: AnalysisResult) -> dict[str, Any]:
    """The headline figures of one analysis, in plain units."""
    drift, est, settings = result.drift, result.estimates, result.settings
    revised_size = est.revised.size_ksloc
    revl = (est.revised.effective_ksloc / revised_size - 1) * 100 if revised_size else 0.0
    per_class = {
        str(row["classification"]): {"tickets": int(row["tickets"]), "size": _r(row["size"])}
        for _, row in drift.per_class.iterrows()
    }
    summary: dict[str, Any] = {
        "size_unit": settings.size_unit,
        "baseline_size": _r(drift.baseline_size),
        "revised_size": _r(drift.revised_size),
        "scope_added": _r(drift.size_added),
        "scope_removed": _r(drift.size_removed),
        "net_scope_change": _r(drift.net_change),
        "scope_drift_percent": _r(drift.drift_percent),
        "effort_person_months": {
            "baseline": _r(est.baseline.person_months),
            "revised": _r(est.revised.person_months),
            "change": _r(est.delta_person_months),
            "change_percent": _r(est.effort_change_percent),
        },
        "duration_months": {
            "baseline": _r(est.baseline.duration_months),
            "revised": _r(est.revised.duration_months),
            "change": _r(est.delta_duration_months),
            "change_percent": _r(est.duration_change_percent),
        },
        "average_staff": {
            "baseline": _r(est.baseline.average_staff),
            "revised": _r(est.revised.average_staff),
        },
        "revl_percent_applied": _r(revl),
        "tickets_by_class": per_class,
        "tickets_total": int(len(result.classified)),
        "tickets_reviewed_by_a_person": int(result.classified.get("reviewed", pd.Series(dtype=bool)).sum()),
    }
    rate = settings.monthly_labour_rate
    if rate:
        baseline_cost = est.baseline.labour_cost(rate)
        revised_cost = est.revised.labour_cost(rate)
        summary["labour_cost"] = {
            "monthly_rate_per_person": _r(rate, 0),
            "baseline": _r(baseline_cost, 0),
            "revised": _r(revised_cost, 0),
            "change": _r(revised_cost - baseline_cost, 0),
        }
    else:
        summary["labour_cost"] = "not estimated: no labour rate was entered in the sidebar"
    return summary


def assumptions(settings: AnalysisSettings) -> list[str]:
    """The assumptions every figure rests on, as quotable sentences."""
    non_nominal = {k: v for k, v in settings.drivers.ratings.items() if v != "N"}
    drivers = (
        "all COCOMO II cost drivers rated Nominal"
        if not non_nominal
        else "COCOMO II drivers changed from Nominal: "
        + ", ".join(f"{k}={v}" for k, v in sorted(non_nominal.items()))
    )
    return [
        f"{settings.conversion.sloc_per_story_point:g} lines of code per story point (a placeholder, not measured)",
        f"refinements count at {settings.refinement_weight:.0%} of their size as added scope",
        drivers,
        "rework from refinements and removals is "
        + ("included" if settings.link_drift_to_revl else "excluded")
        + " via COCOMO II's REVL factor",
        "classifications come from the "
        + ("rule-based" if settings.classifier == "rule" else "learned")
        + " classifier plus any reviewer corrections",
    ]


def _ticket_rows(result: AnalysisResult) -> pd.DataFrame:
    frame = result.classified.copy()
    frame["impact"] = frame["net_contribution"].abs()
    return frame


# --------------------------------------------------------------------------
# Tool implementations
# --------------------------------------------------------------------------
def _get_project_summary(ctx: AgentContext, _: dict[str, Any]) -> dict[str, Any]:
    return {
        "project": ctx.clean(ctx.project_name, 120),
        "summary": summarise(ctx.result),
        "assumptions": assumptions(ctx.settings),
    }


def _list_tickets(ctx: AgentContext, args: dict[str, Any]) -> dict[str, Any]:
    frame = _ticket_rows(ctx.result)
    classification = str(args.get("classification") or "").strip()
    if classification:
        if classification not in CLASSES:
            raise ToolError(f"Unknown classification {classification!r}. Use one of: {', '.join(CLASSES)}.")
        frame = frame.loc[frame["final_class"] == classification]
    try:
        limit = max(1, min(50, int(args.get("limit") or 15)))
    except (TypeError, ValueError):
        raise ToolError("limit must be a whole number.") from None
    frame = frame.sort_values(["impact", "ticket_id"], ascending=[False, True]).head(limit)
    return {
        "sorted_by": "absolute scope impact, largest first",
        "count": int(len(frame)),
        "tickets": [
            {
                "ticket_id": ctx.clean(row["ticket_id"], 60),
                "title": ctx.clean(row.get("title", ""), 160),
                "classification": row["final_class"],
                "size": _r(row["final_size"]),
                "net_scope_change": _r(row["net_contribution"]),
                "reviewed_by_a_person": bool(row.get("reviewed", False)),
            }
            for _, row in frame.iterrows()
        ],
    }


def _find_ticket(ctx: AgentContext, ticket_id: Any) -> pd.Series:
    wanted = str(ticket_id or "").strip()
    match = ctx.result.classified.loc[ctx.result.classified["ticket_id"].astype(str) == wanted]
    if match.empty:
        raise ToolError(f"No ticket with id {wanted!r}. Use list_tickets to see valid ids.")
    return match.iloc[0]


def _get_ticket(ctx: AgentContext, args: dict[str, Any]) -> dict[str, Any]:
    row = _find_ticket(ctx, args.get("ticket_id"))
    created = row.get("created_date")
    return {
        "ticket_id": ctx.clean(row["ticket_id"], 60),
        "title": ctx.clean(row.get("title", ""), 200),
        "description": ctx.clean(row.get("description", "")),
        "classification": row["final_class"],
        "classifier_prediction": row.get("predicted_class"),
        "changed_by_reviewer": bool(row.get("class_changed_by_reviewer", False)),
        "classifier_rationale": ctx.clean(row.get("rationale", ""), 500),
        "closest_requirement": {
            "requirement_id": str(row.get("matched_requirement_id", "")),
            "title": ctx.clean(row.get("matched_requirement_title", ""), 160),
            "word_overlap_similarity": _r(row.get("similarity", 0.0), 2),
        },
        "size": _r(row["final_size"]),
        "net_scope_change": _r(row["net_contribution"]),
        "created_date": "" if created is None or pd.isna(created) else str(created)[:10],
    }


def _get_requirement(ctx: AgentContext, args: dict[str, Any]) -> dict[str, Any]:
    wanted = str(args.get("requirement_id") or "").strip()
    match = ctx.baseline.loc[ctx.baseline["requirement_id"].astype(str) == wanted]
    if match.empty:
        raise ToolError(f"No requirement with id {wanted!r}. Use list_requirements to see valid ids.")
    row = match.iloc[0]
    related = ctx.result.classified.loc[
        ctx.result.classified["matched_requirement_id"].astype(str) == wanted
    ]
    return {
        "requirement_id": wanted,
        "title": ctx.clean(row.get("title", ""), 200),
        "description": ctx.clean(row.get("description", "")),
        "size": _r(row.get("size", 0.0)),
        "tickets_matched_to_it": [
            {"ticket_id": ctx.clean(t["ticket_id"], 60), "classification": t["final_class"]}
            for _, t in related.iterrows()
        ],
    }


def _list_requirements(ctx: AgentContext, _: dict[str, Any]) -> dict[str, Any]:
    return {
        "requirements": [
            {
                "requirement_id": str(row["requirement_id"]),
                "title": ctx.clean(row.get("title", ""), 160),
                "size": _r(row.get("size", 0.0)),
            }
            for _, row in ctx.baseline.head(150).iterrows()
        ],
        "total": int(len(ctx.baseline)),
    }


def _id_list(value: Any, field_name: str) -> list[str]:
    if value in (None, ""):
        return []
    if not isinstance(value, list):
        raise ToolError(f"{field_name} must be a list.")
    return [str(v).strip() for v in value if str(v).strip()]


def _pairs(value: Any, field_name: str, key: str, val: str) -> list[tuple[str, Any]]:
    if value in (None, ""):
        return []
    if not isinstance(value, list):
        raise ToolError(f"{field_name} must be a list of objects with '{key}' and '{val}'.")
    pairs = []
    for item in value:
        if not isinstance(item, dict) or key not in item or val not in item:
            raise ToolError(f"Each {field_name} entry needs '{key}' and '{val}'.")
        pairs.append((str(item[key]).strip(), item[val]))
    return pairs


def run_what_if(ctx: AgentContext, args: dict[str, Any]) -> dict[str, Any]:
    """Re-run the full analysis with the requested changes; report both sides."""
    known = set(ctx.tickets["ticket_id"].astype(str))
    applied: list[str] = []

    exclude = _id_list(args.get("exclude_tickets"), "exclude_tickets")
    for ticket_id in exclude:
        if ticket_id not in known:
            raise ToolError(f"Cannot exclude unknown ticket {ticket_id!r}.")
    tickets = ctx.tickets.loc[~ctx.tickets["ticket_id"].astype(str).isin(exclude)].copy()
    if exclude:
        applied.append("excluded tickets (work not done): " + ", ".join(exclude))
    if tickets.empty:
        raise ToolError("Excluding those tickets leaves nothing to analyse.")
    remaining = set(tickets["ticket_id"].astype(str))

    overrides = {k: v for k, v in ctx.overrides.items() if k in remaining}
    for ticket_id, classification in _pairs(args.get("reclassify"), "reclassify", "ticket_id", "classification"):
        if ticket_id not in remaining:
            raise ToolError(f"Cannot reclassify {ticket_id!r}: unknown or excluded ticket.")
        if classification not in CLASSES:
            raise ToolError(f"Unknown classification {classification!r}. Use one of: {', '.join(CLASSES)}.")
        overrides[ticket_id] = classification
        applied.append(f"{ticket_id} treated as {classification}")

    size_overrides = {k: v for k, v in ctx.size_overrides.items() if k in remaining}
    for ticket_id, size in _pairs(args.get("resize"), "resize", "ticket_id", "size"):
        if ticket_id not in remaining:
            raise ToolError(f"Cannot resize {ticket_id!r}: unknown or excluded ticket.")
        try:
            size = float(size)
        except (TypeError, ValueError):
            raise ToolError(f"Size for {ticket_id} must be a number.") from None
        if size < 0:
            raise ToolError("Sizes cannot be negative.")
        size_overrides[ticket_id] = size
        applied.append(f"{ticket_id} resized to {size:g}")

    settings = ctx.settings
    changes: dict[str, Any] = {}
    if args.get("refinement_weight") is not None:
        weight = float(args["refinement_weight"])
        if not 0.0 <= weight <= 1.0:
            raise ToolError("refinement_weight must be between 0 and 1.")
        changes["refinement_weight"] = weight
        applied.append(f"refinements counted at {weight:.0%}")
    if args.get("sloc_per_story_point") is not None:
        sloc = float(args["sloc_per_story_point"])
        if sloc <= 0:
            raise ToolError("sloc_per_story_point must be positive.")
        changes["conversion"] = SizeConversion(
            sloc_per_story_point=sloc,
            sloc_per_function_point=settings.conversion.sloc_per_function_point,
        )
        applied.append(f"{sloc:g} lines of code per story point")
    if args.get("monthly_labour_rate") is not None:
        rate = float(args["monthly_labour_rate"])
        if rate < 0:
            raise ToolError("monthly_labour_rate cannot be negative.")
        changes["monthly_labour_rate"] = rate or None
        applied.append(f"labour rate {rate:,.0f} per person-month")
    if args.get("include_rework") is not None:
        changes["link_drift_to_revl"] = bool(args["include_rework"])
        applied.append("rework (REVL) " + ("included" if changes["link_drift_to_revl"] else "excluded"))
    ratings = _pairs(args.get("cocomo_ratings"), "cocomo_ratings", "driver", "rating")
    if ratings:
        merged = dict(settings.drivers.ratings)
        for driver, rating in ratings:
            driver, rating = driver.upper(), str(rating).upper()
            if driver not in SCALE_FACTORS and driver not in EFFORT_MULTIPLIERS:
                raise ToolError(f"Unknown COCOMO driver {driver!r}.")
            merged[driver] = rating
            applied.append(f"{driver} rated {rating}")
        try:
            changes["drivers"] = CocomoDrivers(ratings=merged, revl_percent=settings.drivers.revl_percent)
        except ValueError as exc:
            raise ToolError(str(exc)) from None
    scenario_settings = dataclasses.replace(settings, **changes) if changes else settings

    if not applied:
        raise ToolError("No change was requested. Pass at least one change to compare.")

    try:
        scenario = run_analysis(
            ctx.baseline,
            tickets,
            scenario_settings,
            overrides=overrides,
            size_overrides=size_overrides,
            training_data=ctx.training_data,
        )
    except ValueError as exc:
        raise ToolError(f"The analysis rejected this scenario: {exc}") from None

    now, then = summarise(ctx.result), summarise(scenario)
    # Deltas from the unrounded results: subtracting two rounded figures can
    # be 0.1 off the engine's own difference.
    current_est, scenario_est = ctx.result.estimates.revised, scenario.estimates.revised
    comparison = {
        "scope_drift_percent": _r(scenario.drift.drift_percent - ctx.result.drift.drift_percent),
        "revised_size": _r(scenario.drift.revised_size - ctx.result.drift.revised_size),
        "effort_person_months": _r(scenario_est.person_months - current_est.person_months),
        "duration_months": _r(scenario_est.duration_months - current_est.duration_months),
        "average_staff": _r(scenario_est.average_staff - current_est.average_staff),
    }
    current_rate, scenario_rate = ctx.settings.monthly_labour_rate, scenario_settings.monthly_labour_rate
    if current_rate and scenario_rate:
        comparison["labour_cost"] = _r(
            scenario_est.labour_cost(scenario_rate) - current_est.labour_cost(current_rate), 0
        )
    return {
        "changes_applied": applied,
        "current": now,
        "scenario": then,
        "scenario_minus_current": comparison,
        "note": "Both sides computed by DriftGuard's engine. The project itself was not changed.",
    }


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------
_PAIR_ITEMS = lambda key, key_desc, val, val_schema: {  # noqa: E731
    "type": "array",
    "items": {
        "type": "object",
        "properties": {key: {"type": "string", "description": key_desc}, val: val_schema},
        "required": [key, val],
    },
}

TOOLS: dict[str, tuple[ToolSpec, Callable[[AgentContext, dict[str, Any]], dict[str, Any]]]] = {
    "get_project_summary": (
        ToolSpec(
            "get_project_summary",
            "Headline figures for the project as it stands: baseline and revised size, scope drift, "
            "effort, duration, staffing, labour cost if a rate was set, ticket counts by class, "
            "and the assumptions behind them. Call this first for any overview question.",
            {"type": "object", "properties": {}},
        ),
        _get_project_summary,
    ),
    "list_tickets": (
        ToolSpec(
            "list_tickets",
            "Tickets sorted by how much they move scope, largest first. Optionally filter by class.",
            {
                "type": "object",
                "properties": {
                    "classification": {
                        "type": "string",
                        "description": "Optional filter: " + ", ".join(CLASSES) + ". Leave empty for all.",
                    },
                    "limit": {"type": "integer", "description": "How many tickets to return (1-50, default 15)."},
                },
            },
        ),
        _list_tickets,
    ),
    "get_ticket": (
        ToolSpec(
            "get_ticket",
            "Full details of one ticket: text, classification, the classifier's rationale, its closest "
            "baseline requirement and its effect on scope.",
            {
                "type": "object",
                "properties": {"ticket_id": {"type": "string", "description": "Ticket id, e.g. T-304."}},
                "required": ["ticket_id"],
            },
        ),
        _get_ticket,
    ),
    "get_requirement": (
        ToolSpec(
            "get_requirement",
            "One baseline requirement with the tickets matched to it.",
            {
                "type": "object",
                "properties": {"requirement_id": {"type": "string", "description": "Requirement id, e.g. R-07."}},
                "required": ["requirement_id"],
            },
        ),
        _get_requirement,
    ),
    "list_requirements": (
        ToolSpec(
            "list_requirements",
            "The agreed baseline requirements: id, title and size.",
            {"type": "object", "properties": {}},
        ),
        _list_requirements,
    ),
    "run_what_if": (
        ToolSpec(
            "run_what_if",
            "Re-run the full analysis with hypothetical changes and compare against the current figures. "
            "Use for any 'what if' question. Excluding a ticket means that work is not done (a rejected or "
            "deferred change request). Nothing in the real project changes.",
            {
                "type": "object",
                "properties": {
                    "exclude_tickets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ticket ids to leave out, as if the work is not done.",
                    },
                    "reclassify": _PAIR_ITEMS(
                        "ticket_id", "Ticket id.", "classification",
                        {"type": "string", "description": "One of: " + ", ".join(CLASSES)},
                    ),
                    "resize": _PAIR_ITEMS(
                        "ticket_id", "Ticket id.", "size", {"type": "number", "description": "New size."}
                    ),
                    "refinement_weight": {
                        "type": "number",
                        "description": "Share of a refinement's size counted as added scope, 0 to 1.",
                    },
                    "sloc_per_story_point": {"type": "number", "description": "Lines of code per story point."},
                    "monthly_labour_rate": {"type": "number", "description": "Cost of one person-month."},
                    "include_rework": {
                        "type": "boolean",
                        "description": "Whether rework from refinements and removals inflates effort (REVL).",
                    },
                    "cocomo_ratings": _PAIR_ITEMS(
                        "driver", "COCOMO II driver code, e.g. CPLX, ACAP, PCAP, TEAM.", "rating",
                        {"type": "string", "description": "VL, L, N, H, VH or XH."},
                    ),
                },
            },
        ),
        run_what_if,
    ),
}


def tool_specs() -> list[ToolSpec]:
    return [spec for spec, _ in TOOLS.values()]


def execute(ctx: AgentContext, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Run one tool. Returns ``(result, is_error)``; errors go back to the model."""
    if name not in TOOLS:
        return {"error": f"Unknown tool {name!r}. Available: {', '.join(TOOLS)}."}, True
    _, function = TOOLS[name]
    try:
        result = function(ctx, dict(arguments or {}))
    except ToolError as exc:
        return {"error": str(exc)}, True
    # Round-trip through JSON so the model sees exactly what the guard checks.
    return json.loads(json.dumps(result, default=str)), False
