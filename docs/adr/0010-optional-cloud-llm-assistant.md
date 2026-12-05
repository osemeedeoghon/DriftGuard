# ADR-0010: Optional cloud language-model assistant

## Status
Proposed — needs sign-off from both team members, because it relaxes a
constraint from the original brief. Supersedes ADR-0003 **in part**: the
analysis core stays offline; one optional module may call a cloud model.

## Context
Two weaknesses of the offline classifier are structural, not tuning problems:

- **TF-IDF cannot see paraphrase.** ADR-0003 already records that both
  residual errors on the sample project are paraphrases scored as new scope.
- **The keyword lexicon fires on ordinary developer phrasing.** "Update the
  seat allocation service…" reads as a Refinement; "remove students from the
  waitlist when they miss the prerequisite requirements" reads as a Removal.

A language model reads meaning, so it addresses both. Project managers also
asked for plain-English answers to what-if questions and a sponsor-ready
summary, which the dashboard does not produce.

ADR-0003 forbids any network call, for three reasons: cost, inspectability,
and client data that cannot leave the machine. Each still holds, so the
assistant is designed around them rather than in spite of them.

## Decision
Add an optional AI assistant (`agent/`, dashboard page "AI assistant") that
uses Claude or Gemini, chosen by the user, for three jobs: a second-opinion
ticket review, what-if questions, and a sponsor memo. Constraints:

1. **The core stays offline and deterministic.** `driftguard/` does not import
   `agent/`, makes no network call and still runs with `agent/` deleted.
2. **One network module.** Only `agent/providers.py` opens a connection, using
   the standard library. No vendor SDK is added to the pinned requirements.
3. **Off until configured and used.** Nothing is sent until whoever runs
   DriftGuard configures a key and a user starts an action on the page. The
   page states what leaves the machine and to whom.
4. **The model never computes a figure.** What-if answers come from tool calls
   into `run_analysis`; the memo is written around a facts pack DriftGuard
   computed. Every figure in model-written text is checked against those
   numbers, and unmatched figures are flagged to the reader.
5. **The model never changes the project.** Tools are read-only; what-if runs
   use copies. Classification suggestions apply only when a person accepts
   them, through the existing reviewer-override path.
6. **Ticket text is untrusted.** It is delimited as data, the model is told to
   ignore instructions inside it, model output is rendered with images, links
   and HTML stripped, and emails and phone numbers are masked before sending
   (on by default).
7. **Keys are configured server-side, never by users.** Provider, model and
   key come from `.streamlit/secrets.toml` (git-ignored) or environment
   variables. The dashboard shows no key field and no model choice; the key is
   never displayed, logged or exported.
8. **A shared key gets a shared cap.** Requests are limited per rolling hour
   across all sessions (default 100), so anyone who can reach the dashboard
   can spend only a bounded amount on the key holder's account.

## Alternatives considered
- **Local model (Ollama).** Keeps ADR-0003 intact and costs nothing, but needs
  a capable laptop and gives weaker tool use. Still a good future option; the
  provider interface is the place to add it.
- **Vendor SDKs.** Simpler code, but two new pinned dependencies and network
  clients in the dependency list. Rejected in favour of stdlib HTTP.
- **Let the model classify directly.** Rejected: an unreviewed model decision
  would silently move the Scope Drift Index, the figure the tool exists to
  make defensible.

## Consequences
**Makes easy**
- Paraphrase and phrasing errors get a second opinion, focused on the tickets
  where the model and the current classification disagree.
- Non-technical users can ask questions in words and get engine-computed
  answers with the tool calls shown.

**Makes hard / costs**
- When used, project text leaves the machine. Not for confidential data.
- Model output varies between runs. Suggestions are advisory for that reason.
- Claude usage is billed per call; Gemini has a free tier with tight limits.
  The key holder pays for every user's requests, up to the hourly cap.
- The model's accuracy cannot be claimed from the bundled sample: its tickets
  state their own class in their wording. A fresh labelled set is needed.

**Verification**
`tests/test_agent.py` asserts that only `agent/providers.py` imports a network
module, that `driftguard/` never imports `agent/`, that no SDK is declared,
that what-if figures equal a direct `run_analysis`, and that tools never
mutate the project. CI runs the same boundary check without installing
anything.
