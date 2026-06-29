"""Budget & time governor.

Hard caps on wall-time, fetch count and (best-effort) USD. The pipeline asks the
tracker before every spendable action; when a cap is hit the tracker says "stop"
and the pipeline degrades gracefully — returning a partial, clearly-labelled brief
rather than overrunning.

Time is read via an injected clock so tests stay deterministic (no Date.now in the
hot path; the production clock is ``time.monotonic``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from .config import COST_ESTIMATES
from .schema import CostReport


@dataclass
class BudgetTracker:
    max_usd: float
    max_wall_seconds: float
    max_fetches: int
    clock: Callable[[], float] = time.monotonic

    _start: float = field(default=0.0, init=False)
    usd: float = field(default=0.0, init=False)
    tokens: int = field(default=0, init=False)
    fetches: int = field(default=0, init=False)
    searches: int = field(default=0, init=False)
    notes: list[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._start = self.clock()

    # --- queries ----------------------------------------------------------- #
    def elapsed(self) -> float:
        return self.clock() - self._start

    def time_left(self) -> float:
        return max(0.0, self.max_wall_seconds - self.elapsed())

    def over_time(self) -> bool:
        return self.elapsed() >= self.max_wall_seconds

    def over_budget(self) -> bool:
        return self.usd >= self.max_usd

    def over_fetches(self) -> bool:
        return self.fetches >= self.max_fetches

    def exhausted(self) -> bool:
        return self.over_time() or self.over_budget() or self.over_fetches()

    def can_fetch(self) -> bool:
        """Reserve headroom: leave a slice of time so we can still synthesise &
        write after the last fetch."""
        return not (self.over_budget() or self.over_fetches() or self.time_left() < 5.0)

    def can_synthesize(self) -> bool:
        return not self.over_budget() and self.time_left() > 2.0

    # --- spend ------------------------------------------------------------- #
    def note_fetch(self, kind: str) -> None:
        self.fetches += 1
        self.usd += COST_ESTIMATES.get(kind, 0.0)

    def note_search(self, kind: str) -> None:
        self.searches += 1
        self.usd += COST_ESTIMATES.get(kind, 0.0)

    def note_llm(self, tokens: int, usd: float | None = None) -> None:
        self.tokens += tokens
        self.usd += usd if usd is not None else COST_ESTIMATES["anthropic_synthesis"]

    def note(self, msg: str) -> None:
        if msg not in self.notes:
            self.notes.append(msg)

    def report(self) -> CostReport:
        return CostReport(
            usd=round(self.usd, 4),
            tokens=self.tokens,
            fetches=self.fetches,
            searches=self.searches,
            wall_seconds=round(self.elapsed(), 2),
        )
