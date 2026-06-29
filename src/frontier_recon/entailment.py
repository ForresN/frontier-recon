"""Tier-3 semantic entailment — the advisory guard.

Tiers 0-2 prove a quote is *verbatim present* in a fetched source. That is provenance,
not support: a real quote can still be the wrong evidence for a claim. This module asks
an LLM judge, for each (claim, quote) pair, "does the quote actually SUPPORT the claim?"
and annotates a score onto the claim.

It is **advisory**: it never fails the build. Per the project's CI design, LLM
nondeterminism stays out of the hard gate; weakly-supported claims are flagged in the
brief (and surfaced as guard advisories) so a human/harness can discount them.

The judge is a thin, injectable interface (anything with ``complete_json``), so tests
run with a deterministic fake and no network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .schema import Brief, Claim, EntailmentVerdict


class JsonCompleter(Protocol):
    def available(self) -> bool: ...
    def complete_json(self, system: str, user: str, max_tokens: int = ...,
                      temperature: float = ...) -> tuple[dict, int]: ...


@dataclass
class EntailmentReport:
    judged: int = 0
    weak: int = 0
    advisories: list[str] = field(default_factory=list)
    tokens: int = 0
    skipped_reason: str | None = None

    def summary(self) -> str:
        if self.skipped_reason:
            return f"entailment: skipped ({self.skipped_reason})"
        return (f"entailment: judged {self.judged} claim(s), "
                f"{self.weak} flagged weakly-supported")


_SYSTEM = """You are a strict entailment judge for a research-citation tool. For each \
item you are given a CLAIM and a QUOTE that was extracted verbatim from a source. Decide \
whether the QUOTE, on its own, supports the CLAIM.

Score 0.0-1.0:
  1.0  the quote directly and fully supports the claim
  0.6-0.9 the quote supports the main thrust but not every detail (e.g. a number/date in
          the claim is not in the quote)
  0.3-0.5 the quote is related but does not actually establish the claim
  0.0-0.2 the quote is irrelevant to, or contradicts, the claim
Be conservative: if the claim asserts a specific number/date/ranking that the quote does \
not contain, cap the score at 0.5. Do not use outside knowledge — judge ONLY whether the \
quote supports the claim.

Return ONLY JSON: {"verdicts":[{"id":"<id>","supports":true|false,"score":0.0,\
"rationale":"<=20 words"}]}"""


def _build_items(brief: Brief) -> list[dict]:
    """One item per (claim, citation) pair, using the citation's stored quote."""
    items = []
    cite_index = {c.citation_id: c for c in brief.citations}
    for claim in brief.all_claims():
        # judge against the strongest single quote (first citation) to bound cost;
        # the claim text already aggregates the assertion.
        for cid in claim.citations[:1]:
            cit = cite_index.get(cid)
            if not cit:
                continue
            items.append({
                "id": claim.claim_id,
                "claim": claim.text or getattr(claim, "name", ""),
                "quote": cit.quote,
            })
    return items


def judge_brief(brief: Brief, judge: JsonCompleter, threshold: float = 0.5,
                model_name: str = "") -> EntailmentReport:
    """Annotate ``claim.entailment`` for each judged claim and return a report.
    Mutates the brief in place. Safe to call when the judge is unavailable (no-op)."""
    report = EntailmentReport()
    if judge is None or not judge.available():
        report.skipped_reason = "no LLM judge available"
        return report

    items = _build_items(brief)
    if not items:
        report.skipped_reason = "no cited claims to judge"
        return report

    user = "Judge these items:\n" + _render_items(items)
    try:
        data, tokens = judge.complete_json(_SYSTEM, user, max_tokens=2048)
    except Exception as e:
        report.skipped_reason = f"judge call failed: {type(e).__name__}"
        return report
    report.tokens = tokens

    verdicts = {v.get("id"): v for v in (data.get("verdicts") or []) if isinstance(v, dict)}
    by_id = {c.claim_id: c for c in brief.all_claims()}
    for item in items:
        cid = item["id"]
        claim = by_id.get(cid)
        v = verdicts.get(cid)
        if claim is None or v is None:
            continue
        score = _clamp(v.get("score"))
        weak = score < threshold
        claim.entailment = EntailmentVerdict(
            supports=bool(v.get("supports", score >= threshold)),
            score=score, rationale=str(v.get("rationale", ""))[:200],
            judge_model=model_name, weak=weak,
        )
        report.judged += 1
        if weak:
            report.weak += 1
            report.advisories.append(
                f"[T3 weak-entailment] claim={cid} score={score:.2f} :: "
                f"{claim.entailment.rationale}")
    return report


def _render_items(items: list[dict]) -> str:
    blocks = []
    for it in items:
        blocks.append(f'- id: {it["id"]}\n  claim: {it["claim"]!r}\n  quote: {it["quote"]!r}')
    return "\n".join(blocks)


def _clamp(x) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except (TypeError, ValueError):
        return 0.0
