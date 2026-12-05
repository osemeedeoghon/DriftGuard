# DriftGuard Documentation

Engineering documentation for DriftGuard. Each document states whether its
claims are **measured**, **inspected** or **assumed**, and documents that
describe planned rather than implemented behaviour say so in their title.

## Status

| Area | Document | Status |
|---|---|---|
| **Audit** | [`PROJECT_AUDIT.md`](PROJECT_AUDIT.md) | ✅ Complete — baseline at `fb8c56b` |
| **Roadmap** | [`DEVELOPMENT_ROADMAP.md`](DEVELOPMENT_ROADMAP.md) | ✅ Complete — requirements, phases, traceability |
| **Decisions** | [`adr/`](adr/README.md) | 🟡 0001–0004 retrospective, 0005–0006 accepted, 0010 proposed (AI assistant); further ADRs scheduled |
| **Modelling** | `modelling/` | ⬜ Scheduled — roadmap phase P3 |
| **Architecture** | `architecture/` | ⬜ Scheduled — phase P4 |
| **Testing and QA** | `quality/` | ⬜ Scheduled — phase P5 |
| **Security and deployment** | `security/`, `deployment/` | ⬜ Scheduled — phase P5 |
| **UX and usability** | `ux/` | ⬜ Scheduled — phase P6 (inspection findings currently in audit §4) |
| **Business strategy** | `business/` | ⬜ Scheduled — phase P7, blocked on research not yet performed |
| **AI assistant** | [`adr/0010`](adr/0010-optional-cloud-llm-assistant.md) | 🟡 **Proposed, pending sign-off** — optional, off by default |

Empty sections are listed deliberately. A directory of placeholder files would
imply work that has not happened.

**On the AI assistant.** It is an *optional* page that calls a cloud model, and
it is the one part of DriftGuard that is not offline. It relaxes a constraint
from the original brief, so [ADR-0010](adr/0010-optional-cloud-llm-assistant.md)
is deliberately left at **Proposed** until both team members sign it off. The
analysis path is unaffected: with no API key configured the page explains how
to set one up and sends nothing anywhere, and network access is confined to
`agent/providers.py`, which CI enforces on every push.

## Where to start

- **Assessing the codebase?** → [`PROJECT_AUDIT.md`](PROJECT_AUDIT.md)
- **Planning work?** → [`DEVELOPMENT_ROADMAP.md`](DEVELOPMENT_ROADMAP.md)
- **Wondering why something is the way it is?** → [`adr/`](adr/README.md)
- **Using the application?** → [`../README.md`](../README.md)
- **Presenting it?** → [`../PRESENTATION_GUIDE.md`](../PRESENTATION_GUIDE.md)

## Evidence convention

| Mark | Meaning |
|---|---|
| **[M]** | Measured by running a command; the command is shown |
| **[I]** | Inspected in source, with `file:line` |
| **[A]** | Assumption, estimate or judgement — not evidence |

This exists because DriftGuard's product claim is auditability. Documentation
that blurred measurement and opinion would undercut the thing the tool is for.
