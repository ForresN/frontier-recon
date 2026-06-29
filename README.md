# frontier-recon

**Grounded research reconnaissance.** Given a problem or sub-problem, `frontier-recon`
produces a structured, *fully-cited* brief on the cutting edge — SOTA methods, relevant
repos, benchmarks and current standings — so a research system can **learn from and
combine existing work instead of reinventing the simplest version.** It is the lab's
NIH-avoidance philosophy made mechanical.

> **This is a research aid, not an oracle.** It surveys what it could fetch, cites every
> claim to a stored source, and is loud about what it could not verify. It does not know
> the field; it knows what it read this run. Read the sources before you rely on them.

---

## The one rule: citation discipline

Every non-trivial claim in a brief cites a source **that was actually fetched in that
run**. No source → the claim is dropped or explicitly marked `unverified`. References,
titles, dates, and numbers are never invented. This is enforced mechanically:

- **Claims are data, prose is a render.** The synthesiser emits structured claim objects
  carrying citation ids; the markdown brief is *rendered from* them. There is no path for
  uncited prose to reach the page.
- **Evidence is stored and hashed.** Every fetch is written to an evidence store with its
  URL, raw bytes, `sha256`, and fetch timestamp.
- **A citation only counts if its quote is a verbatim substring of the fetched source.** A
  fabricated number or title is not a substring of anything that was fetched, so it cannot
  survive the guard.
- **CI fails the build** if any claim lacks a backing fetched citation (see
  [Citation enforcement](#citation-enforcement-the-anti-hallucination-guard)).

A recon tool that hallucinates is worse than none — it launders fiction into research.

---

## Install

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Requires Python ≥ 3.10. Runtime deps are just `pydantic` and `httpx` — every provider is
reached over plain HTTP, no vendor SDKs.

## Use

### Library

```python
from frontier_recon import recon

brief = recon(
    "efficient long-context attention for transformers",
    depth="standard",            # quick | standard | deep
    recency_window_days=365,
    budget_usd=1.0,              # soft cost cap
    max_wall_seconds=240,       # hard time cap — degrades gracefully
    max_fetches=40,
)
print(brief.run.status)                 # complete | partial | degraded | failed
print(brief.output_paths["brief_md"])   # rendered brief
```

`recon(problem, **knobs) -> Brief` is the clean interface the research harness calls as
its "investigate" phase. Its **only** side effects are writing the brief (markdown + JSON
sidecar) and the evidence store under `runs/<run_id>/`.

### CLI

```bash
frontier-recon "your problem statement" --depth standard --budget 1.0 --print
frontier-recon audit runs/run_2026...   # re-run the citation guard on a stored run
frontier-recon doctor                    # probe provider connectivity (uses .env)
frontier-recon schema                    # print the brief JSON Schema
```

## Providers (and graceful degradation)

Provider-agnostic adapters behind a common interface. Keys come from the environment —
either real env vars or a local `.env` (auto-loaded; see [`.env.example`](.env.example)).
Absent keys are simply skipped. Run `frontier-recon doctor` to verify each provider with a
minimal authenticated call (it never prints key material).

| Role | Keyed (preferred) | Keyless fallback (always on) |
| --- | --- | --- |
| Search | Tavily | arXiv API, GitHub API, Papers-with-Code, DuckDuckGo |
| Fetch / extract | Firecrawl | dependency-free HTML→text fetcher |
| Synthesis | Anthropic (Claude) | **extractive mode** — claims built verbatim from fetched metadata/abstracts |

With **no keys at all** the tool still runs: it fetches from keyless sources and produces a
grounded-but-shallow `degraded` brief whose every claim is a verbatim fragment of a fetched
source. With keys it produces a richer `complete` brief. Either way, the citation guard
holds.

## What's in a brief

Markdown (human) + a machine-readable JSON sidecar (`brief.json`) with the same content:

1. **Problem framing**
2. **SOTA methods** — what each does + trade-offs, every method cited
3. **Relevant repos** — what each does well, maturity, license
4. **Benchmarks & standings** — leaders with dates
5. **Synthesis** — techniques to combine, candidate novel angle, gaps & opportunities
6. **Recency & confidence**
7. **What I could NOT verify** — explicit
8. **References** — every `[S#]` marker → URL + `sha256` + fetch timestamp

Alongside it, `evidence/` holds one JSON record + the raw bytes per source, so every
citation is auditable after the fact.

## Citation enforcement (the anti-hallucination guard)

Four tiers (`frontier_recon.guard`). **Tiers 0–2 are the hard CI gate** (deterministic, no
network). **Tier 3 (semantic entailment) is advisory** — it annotates weakly-supported
claims but never fails the build.

| Tier | Check | Gate |
| --- | --- | --- |
| 0 | schema validity (pydantic / JSON Schema) | hard |
| 1 | referential integrity & provenance (see below) | **hard** |
| 2 | markdown ↔ JSON parity (no uncited marker smuggled into the render) | hard |
| 3 | semantic entailment — does the quote *support* the claim? | advisory |

Tier-1 fails the build if **any**: a claim is uncited and not flagged `unverified` (1.1);
a citation id is dangling (1.2); a source id is a phantom (1.3); evidence bytes are missing
or re-hash ≠ recorded `sha256` (1.4); evidence was fetched outside the run window (1.5); a
quote is **not a verbatim substring of its source** (1.6); or a provenance link is broken
(1.7).

The pipeline runs `enforce()` on every brief so produced output is always Tier-1 clean
(bad citations dropped; unsupported claims flagged or, in `--strict`, removed). The test
suite then guards against regressions **and proves the guard rejects fabrication** via an
adversarial matrix — one fixture per failure mode, each of which *must* fail:

```bash
pytest -q          # includes test_guard.py: golden passes, every adversarial case fails
```

See `tests/test_guard.py` (`test_fabricated_quote_is_rejected`,
`test_tampered_bytes_are_rejected`, …).

### Tier-3 entailment (advisory)

Implemented in [`entailment.py`](src/frontier_recon/entailment.py). After the hard gate,
an LLM judge scores each (claim, quote) pair 0–1 on whether the quote *actually supports*
the claim (not just whether it's present), annotating `claim.entailment` and flagging
anything below the threshold as **weakly-supported** (rendered as `⚠ weak support`). It is
**on by default when an LLM key is present** (`--no-entailment` to skip,
`--entailment-threshold` to tune) and **never fails the build** — LLM nondeterminism stays
out of CI. In a real run it has caught verbatim-but-irrelevant citations (e.g. a quote
about a repo's license attached to a claim about what the repo does). The judge is an
injectable interface, so `tests/test_entailment.py` exercises it with a deterministic fake
and no network.

## Bounds & guardrails

- **Hard caps** on wall-time and fetch count; a best-effort USD cap. When a cap is hit the
  run stops and returns a **partial**, clearly-labelled brief rather than overrunning.
- **Sandboxed:** no side effects beyond the run directory.
- **Dated:** every brief stamps its generation time and warns it goes stale fast.

## Limitations

Read these before trusting a brief.

- **It only knows what it fetched.** Coverage is bounded by which providers had keys, what
  ranked into the budget, and what was reachable. A clean brief is not a complete survey.
- **Extractive (keyless) mode is shallow.** It arranges verbatim fragments; it does not
  reason across sources, extract trade-offs, or read live leaderboards. Treat it as a
  pointer list, not analysis. Use Anthropic + Tavily/Firecrawl for real synthesis.
- **The guard proves provenance, not truth.** A quote being verbatim in a fetched source
  proves the source said it — not that the source is correct, current, or unbiased. The
  Tier-3 entailment check (does the quote actually support the claim?) is **advisory only**:
  it flags weakly-supported claims but never blocks them, and it is itself an LLM judgement
  that can err. Garbage in a primary source is faithfully cited garbage.
- **Search relevance is imperfect**, especially in keyless mode (arXiv `all:` and GitHub
  repo search are coarse). Off-topic sources can rank in.
- **Benchmark standings are hard.** Live leaderboards change shape and rate-limit; when
  they can't be parsed, the brief says so under "What I could NOT verify" rather than
  guessing.
- **No JS rendering** in the keyless fetcher; SPA/leaderboard pages extract poorly without
  Firecrawl.
- **Recency ≠ correctness.** Newer is weighted up, but a recent preprint is not a settled
  result.
- **It is a starting point for a human or a harness, not a decision.**

## License

Apache-2.0.
