"""AI assistant (optional, ADR-0010).

Three jobs for a cloud language model -- a second-opinion ticket review,
what-if questions answered through DriftGuard's own engine, and a sponsor
memo -- each built so the model cannot change the project or put an
unchecked figure in front of the reader:

* suggestions change nothing until a person accepts them, and acceptance goes
  through the same override path as a manual review;
* every figure in model-written text is checked against what DriftGuard
  computed, and unmatched figures are flagged;
* model output is rendered with images and links stripped and HTML off.

This page never uses ``unsafe_allow_html`` directly. Model text is untrusted.
"""

from __future__ import annotations

import hashlib
import math
import os
from datetime import datetime

import pandas as pd
import streamlit as st

from agent import config as ai_config
from agent import guard, providers, report, review
from agent.loop import ask
from agent.tools import AgentContext
from driftguard import evaluation, features
from driftguard.pipeline import prepare_training_data

from .. import components as ui, state

EXAMPLE_QUESTIONS = (
    "What if we drop T-304?",
    "Which three tickets add the most effort?",
    "What if refinements only counted at 25%?",
)


def render(result) -> None:
    ui.page_header(
        "AI assistant",
        "A language model gives a second opinion on ticket classes, answers "
        "what-if questions and drafts a sponsor memo. Every figure it quotes "
        "comes from DriftGuard's own engine, and nothing changes until you "
        "accept it.",
    )
    provider, config = _configured_provider()
    if provider is None:
        return
    st.caption(
        f"Powered by {config.vendor}. When you run an action on this page, "
        f"requirement and ticket text is sent to {config.data_recipient}, with "
        "email addresses and phone numbers masked first. Everything else in "
        "DriftGuard runs on this machine."
    )

    ctx = _context(result)
    signature = _project_signature()
    review_tab, ask_tab, memo_tab = st.tabs(["Ticket review", "Ask a what-if", "Sponsor memo"])
    with review_tab:
        _review_tab(provider, ctx, result, signature)
    with ask_tab:
        _ask_tab(provider, ctx, signature)
    with memo_tab:
        _memo_tab(provider, ctx, signature)


# --------------------------------------------------------------------------
# Configuration (server-side: users never see a key or choose a model)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _shared_budget(limit: int) -> providers.RequestBudget:
    """One request budget per server process, shared by every session."""
    return providers.RequestBudget(limit)


def _read_secrets() -> dict:
    """The ``[ai]`` table of ``.streamlit/secrets.toml``, or empty."""
    try:
        section = st.secrets.get("ai")
    except Exception:  # noqa: BLE001 - no or unreadable secrets file means "not configured"
        return {}
    return dict(section) if section else {}


def _configured_provider():
    config = ai_config.resolve_config(_read_secrets(), os.environ)
    if config is None:
        ui.empty_state(
            "The AI assistant is not set up yet",
            "Whoever runs DriftGuard adds an API key once, in "
            ".streamlit/secrets.toml (copy secrets.toml.example next to it) or "
            "as an environment variable, then restarts the app. People using "
            "the dashboard never handle keys.",
            icon="🔧",
        )
        return None, None
    try:
        provider = providers.make_provider(
            config.provider,
            api_key=config.api_key,
            model=config.model,
            budget=_shared_budget(config.max_requests_per_hour),
        )
    except providers.ProviderError as exc:
        st.error(f"**The AI assistant is misconfigured.** {exc}", icon="⚠️")
        return None, None
    return provider, config


def _context(result) -> AgentContext:
    baseline = st.session_state.baseline
    training = None
    if result.settings.classifier == "ml" and state.has_labels():
        training = prepare_training_data(baseline, st.session_state.labelled)
    return AgentContext(
        baseline=baseline,
        tickets=st.session_state.tickets,
        settings=result.settings,
        result=result,
        overrides=dict(st.session_state.get("overrides", {})),
        size_overrides=dict(st.session_state.get("size_overrides", {})),
        training_data=training,
        project_name=st.session_state.get("project_name") or "DriftGuard analysis",
        redact_text=True,
    )


def _project_signature() -> str:
    """Identity of the loaded data, so stale AI output is never shown."""
    digest = hashlib.sha256()
    digest.update(str(st.session_state.get("project_name")).encode())
    for frame, column in ((st.session_state.baseline, "requirement_id"), (st.session_state.tickets, "ticket_id")):
        digest.update("|".join(frame[column].astype(str)).encode())
    return digest.hexdigest()


def _stored(key: str, signature: str):
    item = st.session_state.get(key)
    return item if isinstance(item, dict) and item.get("signature") == signature else None


def _failure(exc: Exception) -> None:
    st.error(f"**The model call failed.** {exc}", icon="⚠️")


def _figures_note(unverified: list[str], what: str) -> None:
    if unverified:
        st.warning(
            f"**Check these figures:** {guard.escape_dollars(', '.join(unverified))}. They do not appear in "
            f"DriftGuard's results, so the model produced them itself. Treat this "
            f"{what} as a draft until they are confirmed or removed.",
            icon="🔎",
        )
    else:
        st.caption(f"Every figure in this {what} matches a number DriftGuard computed.")


# --------------------------------------------------------------------------
# Ticket review
# --------------------------------------------------------------------------
def _review_tab(provider, ctx: AgentContext, result, signature: str) -> None:
    ui.section(
        "Second opinion on ticket classes",
        "The model reads each ticket against the whole baseline, so it can "
        "recognise a paraphrase that word matching misses. It suggests; you "
        "decide. Accepted suggestions become reviewer corrections.",
    )
    scope = st.radio(
        "Tickets to review",
        ["All tickets", "Only low-confidence tickets"],
        horizontal=True,
        key="ai_review_scope",
    )
    if scope == "All tickets":
        ids = result.classified["ticket_id"].astype(str).tolist()
    else:
        ids = features.review_queue(result.classified, limit=10_000)["ticket_id"].astype(str).tolist()
    requests = math.ceil(len(ids) / review.BATCH_SIZE) if ids else 0
    st.caption(f"{len(ids)} tickets, sent in {requests} request(s) to {provider.label}.")

    if st.button("Run AI review", type="primary", key="ai_review_run", disabled=not ids):
        with ui.working(f"Asking the model to review {len(ids)} tickets…"):
            try:
                outcome = review.review_tickets(provider, ctx, ticket_ids=ids)
            except providers.ProviderError as exc:
                _failure(exc)
                return
        st.session_state["ai_review"] = {"signature": signature, "outcome": outcome}
        st.session_state["ai_review_version"] = st.session_state.get("ai_review_version", 0) + 1

    stored = _stored("ai_review", signature)
    if stored is None:
        return
    outcome = stored["outcome"]
    compared = review.compare_with_current(outcome.suggestions, result.classified, ctx.baseline)
    counts = review.summary_counts(compared)

    ui.metric_row(
        [
            {"label": "Tickets reviewed", "value": f"{counts['reviewed']}", "footnote": outcome.model},
            {"label": "Agree with current class", "value": f"{counts['agree']}"},
            {
                "label": "Disagree",
                "value": f"{counts['disagree']}",
                "footnote": "where your attention is worth most",
            },
        ]
    )
    if outcome.problems:
        with st.expander(f"{len(outcome.problems)} item(s) the model got wrong or skipped"):
            for problem in outcome.problems:
                st.text(problem)

    show_all = st.toggle("Show agreements as well", value=False, key="ai_review_show_all")
    view = compared if show_all else compared.loc[~compared["agrees"]]
    if view.empty:
        st.success("The model agrees with every current classification.", icon="✅")
    else:
        table = view[
            ["ticket_id", "title", "current_class", "ai_class", "ai_requirement_id", "confidence", "reason"]
        ].copy()
        table.insert(0, "accept", False)
        edited = st.data_editor(
            table,
            hide_index=True,
            use_container_width=True,
            disabled=[c for c in table.columns if c != "accept"],
            column_config={
                "accept": st.column_config.CheckboxColumn("Accept", help="Apply the AI class as a reviewer correction."),
                "ticket_id": "Ticket",
                "title": "Title",
                "current_class": "Current class",
                "ai_class": "AI suggests",
                "ai_requirement_id": "Requirement",
                "confidence": "Confidence",
                "reason": st.column_config.TextColumn("Reason", width="large"),
            },
            key=f"ai_review_editor_{st.session_state.get('ai_review_version', 0)}",
        )
        chosen = edited.loc[edited["accept"].astype(bool) & (edited["ai_class"] != edited["current_class"])]
        if st.button(
            f"Apply {len(chosen)} accepted suggestion(s)",
            type="primary",
            disabled=chosen.empty,
            key="ai_review_apply",
        ):
            _apply(chosen, outcome.model)
            st.rerun()

    _accepted_log()
    _label_check(compared)


def _apply(chosen: pd.DataFrame, model: str) -> None:
    log = st.session_state.setdefault("ai_accepted", [])
    for _, row in chosen.iterrows():
        st.session_state.overrides[str(row["ticket_id"])] = row["ai_class"]
        log.append(
            {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "ticket": str(row["ticket_id"]),
                "from": row["current_class"],
                "to": row["ai_class"],
                "requirement": row["ai_requirement_id"],
                "model": model,
                "reason": row["reason"],
            }
        )
    st.session_state["ai_review_version"] = st.session_state.get("ai_review_version", 0) + 1


def _accepted_log() -> None:
    log = st.session_state.get("ai_accepted") or []
    if log:
        with st.expander(f"Accepted this session ({len(log)})"):
            ui.data_table(pd.DataFrame(log))
            st.caption(
                "Accepted suggestions are ordinary reviewer corrections: undo any "
                "of them on the Ticket review page."
            )


def _label_check(compared: pd.DataFrame) -> None:
    if not state.has_labels() or compared.empty:
        return
    labels = st.session_state.labelled[["ticket_id", "true_class"]].assign(
        ticket_id=lambda f: f["ticket_id"].astype(str)
    )
    scored = compared.merge(labels, on="ticket_id", how="inner").dropna(subset=["true_class"])
    if scored.empty:
        return
    rows = []
    for name, column in (("AI suggestions", "ai_class"), ("Rule-based classifier", "rule_prediction")):
        result = evaluation.evaluate(scored, predicted_column=column, classifier_name=name)
        rows.append(
            {
                "Classifier": name,
                "Accuracy": round(result.accuracy * 100, 1),
                "Macro-F1": round(result.macro_f1, 3),
                "Tickets": result.n_samples,
            }
        )
    ui.section("Against your manual labels", "Both classifiers scored on the tickets the model reviewed.")
    ui.data_table(pd.DataFrame(rows), column_config={"Accuracy": ui.percent_column("Accuracy")})
    if st.session_state.get("source") == "sample":
        st.caption(
            "The bundled sample tickets were written to state their own class "
            "(\"This was not part of the agreed scope\"), so both scores are "
            "optimistic here. A fair comparison needs real tickets."
        )


# --------------------------------------------------------------------------
# What-if questions
# --------------------------------------------------------------------------
def _ask_tab(provider, ctx: AgentContext, signature: str) -> None:
    ui.section(
        "Ask about this project",
        "The model answers by calling DriftGuard's own functions: the project "
        "summary, ticket details and a what-if calculator that re-runs the "
        "full analysis. Figures in the answer are checked against what those "
        "functions returned.",
    )
    chat = _stored("ai_chat", signature)
    if chat is None:
        chat = {"signature": signature, "answers": []}
        st.session_state["ai_chat"] = chat

    for answer in chat["answers"]:
        with st.chat_message("user"):
            st.markdown(guard.sanitize_markdown(answer.question))
        with st.chat_message("assistant"):
            st.markdown(guard.sanitize_markdown(answer.text))
            _figures_note(answer.unverified, "answer")
            if answer.trace:
                with st.expander(f"How this was worked out ({len(answer.trace)} tool call(s))"):
                    for step in answer.trace:
                        st.markdown(f"**{step.tool}**" + (" (error)" if step.is_error else ""))
                        st.json({"arguments": step.arguments, "result": step.result}, expanded=False)

    pending = None
    columns = st.columns(len(EXAMPLE_QUESTIONS))
    for index, (column, example) in enumerate(zip(columns, EXAMPLE_QUESTIONS)):
        if column.button(example, key=f"ai_example_{index}", use_container_width=True):
            pending = example
    with st.form("ai_ask_form", clear_on_submit=True):
        typed = st.text_input(
            "Your question",
            placeholder="e.g. What if we defer T-302 and T-305 to phase two?",
        )
        if st.form_submit_button("Ask", type="primary") and typed.strip():
            pending = typed.strip()

    if chat["answers"] and st.button("Clear conversation", key="ai_chat_clear"):
        chat["answers"] = []
        st.rerun()

    if pending:
        with ui.working("Working it out with DriftGuard's engine…"):
            try:
                answer = ask(provider, ctx, pending, history=chat["answers"])
            except providers.ProviderError as exc:
                _failure(exc)
                return
        chat["answers"].append(answer)
        st.rerun()


# --------------------------------------------------------------------------
# Sponsor memo
# --------------------------------------------------------------------------
def _memo_tab(provider, ctx: AgentContext, signature: str) -> None:
    ui.section(
        "Draft a memo for the sponsor",
        "A one-page, plain-English summary of the scope change and the "
        "decisions it needs. DriftGuard computes the facts first; the model "
        "only writes around them.",
    )
    if st.button("Draft memo", type="primary", key="ai_memo_run"):
        with ui.working("Drafting the memo…"):
            try:
                draft = report.draft_sponsor_memo(provider, ctx)
            except providers.ProviderError as exc:
                _failure(exc)
                return
        st.session_state["ai_memo"] = {"signature": signature, "draft": draft}

    stored = _stored("ai_memo", signature)
    if stored is None:
        return
    draft = stored["draft"]
    _figures_note(draft.unverified, "memo")
    with st.container(border=True):
        st.markdown(draft.markdown)
    st.download_button(
        "Download memo (Markdown)",
        report.memo_file(draft),
        file_name="sponsor_memo.md",
        mime="text/markdown",
    )
    with st.expander("Facts the model was given"):
        st.json(draft.facts, expanded=False)
    st.caption(
        f"Drafted by {draft.model}. Review before sending: the model chose the "
        "wording, and the figures are only as good as the classifications "
        "behind them."
    )
