"""Optional AI assistant for DriftGuard (ADR-0010).

A cloud language model, used for three jobs:

* **Ticket review** (:mod:`agent.review`) -- a second-opinion classification
  of each ticket that a person must accept before it changes anything.
* **What-if questions** (:mod:`agent.loop`) -- answers built from tool calls
  into DriftGuard's own engine (:mod:`agent.tools`); the model never computes
  a figure itself.
* **Sponsor memo** (:mod:`agent.report`) -- prose around a facts pack that
  DriftGuard computed, with every figure checked afterwards.

Off by default. Nothing here runs unless someone opens the AI assistant page,
supplies an API key and starts an action. :mod:`agent.providers` is the only
module in the repository allowed to open a network connection.
"""
