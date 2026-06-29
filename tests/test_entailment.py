"""Tier-3 entailment judge — runs with a deterministic fake judge (no network).

Proves the judge annotates claims, flags weak support, and — critically — that a weak
or failing verdict NEVER breaks the deterministic Tier-0..2 gate (it is advisory).
"""

from __future__ import annotations

from frontier_recon.entailment import judge_brief
from frontier_recon.guard import check_referential_integrity

from ._factory import build_golden


class FakeJudge:
    """Stand-in for an LLM judge: returns preset scores keyed by claim_id."""

    def __init__(self, scores: dict[str, float], tokens: int = 123):
        self.scores = scores
        self.tokens = tokens
        self.calls = 0

    def available(self) -> bool:
        return True

    def complete_json(self, system, user, max_tokens=2048, temperature=0.0):
        self.calls += 1
        verdicts = [
            {"id": cid, "supports": score >= 0.5, "score": score, "rationale": "fake rationale"}
            for cid, score in self.scores.items()
        ]
        return {"verdicts": verdicts}, self.tokens


class UnavailableJudge:
    def available(self) -> bool:
        return False

    def complete_json(self, *a, **k):  # pragma: no cover - must never be called
        raise AssertionError("judge should not be called when unavailable")


def test_entailment_annotates_and_flags_weak(tmp_path):
    brief, store, _ = build_golden(tmp_path)
    judge = FakeJudge({"c_m01": 0.95, "c_r01": 0.20})
    report = judge_brief(brief, judge, threshold=0.5, model_name="fake-judge")

    assert report.judged == 2
    assert report.weak == 1
    assert any("c_r01" in a for a in report.advisories)
    assert report.tokens == 123

    m = brief.claim_by_id("c_m01")
    r = brief.claim_by_id("c_r01")
    assert m.entailment is not None and m.entailment.supports and not m.entailment.weak
    assert r.entailment is not None and r.entailment.weak and r.entailment.score == 0.20
    assert r.entailment.judge_model == "fake-judge"


def test_entailment_skips_when_judge_unavailable(tmp_path):
    brief, store, _ = build_golden(tmp_path)
    report = judge_brief(brief, UnavailableJudge())
    assert report.judged == 0
    assert report.skipped_reason


def test_entailment_is_advisory_not_a_hard_gate(tmp_path):
    """The whole point: a damning entailment verdict must not fail the build."""
    brief, store, _ = build_golden(tmp_path)
    judge = FakeJudge({"c_m01": 0.0, "c_r01": 0.0})
    judge_brief(brief, judge, threshold=0.5)
    # Tier-1 (deterministic) still passes — entailment only annotates.
    assert check_referential_integrity(brief, store).ok


def test_entailment_survives_malformed_judge_output(tmp_path):
    brief, store, _ = build_golden(tmp_path)

    class BadJudge:
        def available(self):
            return True

        def complete_json(self, *a, **k):
            return {"unexpected": "shape"}, 5

    report = judge_brief(brief, BadJudge())
    # no verdicts -> nothing annotated, but no crash and gate intact
    assert report.judged == 0
    assert check_referential_integrity(brief, store).ok
