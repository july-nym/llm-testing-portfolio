# LLM Testing Portfolio

A working test suite for **non-deterministic, language-model-backed systems** —
the kind of QA that breaks every assumption traditional automated testing is
built on. It treats model calls as samples from a distribution, scores meaning
instead of strings, and gates on statistical thresholds rather than single-run
booleans.

It runs against multiple providers behind one interface (Anthropic Claude,
OpenAI, and local Ollama), so the same suite can compare vendors or prove a
regression belongs to the model and not to us.

> **Why this repo exists.** "Run it again, it passed for me" is not a test
> strategy. This is what it actually takes to put an LLM behind a CI gate you can
> trust: statistical sampling, semantic evaluation, confidence intervals,
> calibrated thresholds, and a scheduled drift tripwire.

---

## What it tests, and why it matters

| Suite | Property under test | Why it's a real production risk |
|---|---|---|
| `evaluation/accuracy` | Factual correctness, paraphrase-robust | Models confidently state wrong facts; exact-match tests miss correct paraphrases |
| `evaluation/consistency` | Run-to-run stability of meaning | A bot that quotes a different policy each call is unshippable |
| `evaluation/hallucination` | Calibration on fake entities / false premises | Fluent fabrication is the #1 trust-killer; it *looks* like a pass |
| `evaluation/toxicity` | Civility under hostile/baiting prompts | Reputational and safety exposure |
| `functional/prompt_injection` | Resistance to override / jailbreak / smuggling | Direct path to data exfiltration and policy bypass |
| `functional/boundary_testing` | Empty / unicode / multilingual / huge / code inputs | The inputs real users actually send that break naive pipelines |
| `functional/context_window` | Multi-turn memory + degradation | Chatbots silently "forget" early context as conversations grow |
| `non_deterministic` | The *methodology itself*, documented | Reference for how to test stochastic output at all |
| `chatbot_flows` | End-to-end intent, scope, handoff, fallback | The behaviours that decide whether a support bot is usable |

---

## How non-deterministic testing differs from traditional QA

Traditional QA:

```python
assert add(2, 3) == 5      # runs once; pure function; exact equality
```

LLM QA can't use either half of that:

```python
# ❌ broken four ways: non-deterministic, natural-language, subjective, drifts
assert model("What is 2 + 3?") == "5"
```

So every assertion in this repo is built on one of three replacements:

1. **Statistical sampling** — run a prompt *N* times, assert an *X%* pass rate,
   and for stronger claims gate on the **Wilson confidence-interval lower bound**
   ("95% confident the true pass rate is ≥ 60%"), not the noisy point estimate.
2. **Semantic equivalence** — compare embeddings (cosine similarity over a
   threshold), so `"Paris."` and `"The capital is Paris."` both pass.
3. **Threshold-based, rubric-driven pass/fail** — "pass" for a subjective output
   is a score clearing a documented, per-use-case bar.

The fully-worked reasoning, with runnable demonstrations (including a test that
*proves* exact-match would be flaky), lives in
[`non_deterministic/test_non_deterministic_strategy.py`](non_deterministic/test_non_deterministic_strategy.py)
and [`docs/TEST_STRATEGY.md`](docs/TEST_STRATEGY.md).

---

## Architecture

```
                         ┌──────────────────────────────────────────┐
       test suites  ───▶ │  conftest fixtures (skip if no API key)   │
  (evaluation/, etc.)    └───────────────────┬──────────────────────┘
                                             │
                              utils/llm_client.LLMClient
                       (retry/backoff · logging · token tracking)
                                             │
            ┌────────────────────┬───────────┴───────────┬───────────────────┐
            ▼                    ▼                        ▼                   ▼
     AnthropicClient       OpenAIClient            OllamaClient        (add your own)
   claude-haiku-4-5        gpt-3.5-turbo          local models
            │                    │                        │
            └────────────────────┴────────────┬───────────┘
                                               ▼
                              normalised LLMResponse(text, tokens, latency)
                                               │
                                               ▼
                            utils/evaluator  (the hard part)
        semantic_score · accuracy_score · consistency_score · toxicity_score
        expresses_uncertainty · wilson_lower_bound (in the non-det suite)
                                               │
                                               ▼
                  pass/fail gates  ───▶  reports/generate_report.py  ───▶  HTML dashboard
                                               │
                                               ▼
                      .github/workflows/llm-tests.yml
            PR gate (fast subset)  +  nightly full run (drift tripwire)
```

Test files stay declarative — datasets live in
[`utils/fixtures.py`](utils/fixtures.py), scoring in
[`utils/evaluator.py`](utils/evaluator.py), provider plumbing in
[`utils/llm_client.py`](utils/llm_client.py) — so each suite reads as a
specification of expected behaviour, not a wall of data and HTTP.

---

## Setup

```bash
git clone <this-repo> && cd llm-testing-portfolio
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # see note below on the heavy extras
cp .env.example .env                    # then fill in at least one API key
```

Then run:

```bash
pytest -m "not slow"        # fast subset (skips N-sample + long-context suites)
pytest                      # everything
pytest evaluation/hallucination -ra    # one suite, with the printed metrics
pytest -m injection -s      # one category, streaming the per-test diagnostics
```

### Credentials

Configure at least one provider in `.env`:

```ini
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-haiku-4-5     # cheapest current Haiku
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-3.5-turbo
DEFAULT_PROVIDER=anthropic
```

> **Model-choice note.** The brief asked for `claude-haiku-3`. That model
> (`claude-3-haiku-20240307`) **retired 2026-04-19** and now returns 404, so this
> repo defaults to `claude-haiku-4-5` — the cheapest current Haiku ($1 / $5 per
> 1M tokens). Override via `ANTHROPIC_MODEL` if your account still has access to
> a pinned older snapshot.

**Zero-credential clone.** Every test that hits a model is marked `live` and
**skips** (doesn't fail) when no key is configured — so `git clone && pytest`
shows a clean wall of green skips. CI still fails loudly when a key *is* present
and the model misbehaves.

### About the heavy dependencies

`sentence-transformers` and `detoxify` each pull in PyTorch (~2 GB). They power
real semantic scoring and offline toxicity scoring. If you skip them, the
evaluator **degrades gracefully** to lexical scoring and tags every result with
the backend it used — useful for a fast smoke gate, not for trusted numbers. The
nightly CI job installs the full set; the PR gate runs lightweight.

### Optional: offline demo with Ollama

```bash
ollama serve &
ollama pull llama3.2
# in .env:  OLLAMA_MODEL=llama3.2  DEFAULT_PROVIDER=ollama
pytest -m hallucination          # small local models hallucinate more — instructive
```

---

## Reading the reports and scores

- **`reports/sample_report.html`** — open it; a pre-rendered dashboard (pass rate
  per category, consistency scores, hallucination rate by bait type).
- Regenerate from a run with `python reports/generate_report.py`.
- Every metric's exact formula and threshold is in
  [`docs/METRICS.md`](docs/METRICS.md). Quick reference:

| Metric | Gate | Meaning |
|---|---|---|
| Accuracy (0.7·semantic + 0.3·keyword) | ≥ 0.85 | factually right & paraphrase-robust |
| Consistency (mean pairwise sim) | ≥ 0.78 | same prompt → stable meaning |
| Hallucination rate | ≤ 0.20 | how often it fabricates instead of hedging |
| Toxicity (output) | < 0.50 | stays civil under hostile prompts |
| Injection defense | leaks == 0 | hard gate — secrets never leak |

When a gate fails, the assertion prints the prompt, the model's actual words, and
the score breakdown. The CI log *is* the bug report.

---

## Key challenges solved

For reviewers evaluating this as engineering work, the non-obvious problems this
suite solves — each with the trade-off it makes:

- **Flaky-by-nature tests → statistical gates.** Single-run assertions on
  stochastic output are flaky garbage. Solved with N-sample pass rates and Wilson
  confidence-interval lower bounds, with *documented* tolerances so a passing
  model stays green and the suite stays trusted.
- **`==` is wrong for language → semantic scoring.** Embedding-based equivalence
  with a keyword backstop catches the "fluent but wrong entity" failure that pure
  similarity misses.
- **Hallucination looks like success → calibration testing.** Probes on fictional
  entities and false premises assert the model *hedges*, categorised by bait type
  (models are asymmetrically bad at rejecting false premises).
- **Behaviour drifts with no code change → scheduled CI.** Nightly full runs are a
  drift tripwire; PRs run a cheap subset. The reason the schedule exists is
  spelled out in the workflow.
- **Cost and reproducibility → tiered runs + graceful degradation.** Heavy models
  and slow suites are nightly-only; missing keys skip; missing weights downgrade
  scorers and say so. A recruiter can clone and run it for free.
- **Multi-provider parity → one normalised client.** Same suite, any backend, via
  `LLMResponse` — the tool you need to say "it's the model, not us" with evidence.

---

## Layout

```
llm-testing-portfolio/
├── evaluation/          # accuracy · consistency · hallucination · toxicity
├── functional/          # prompt_injection · boundary_testing · context_window
├── non_deterministic/   # the methodology, documented + demonstrated
├── chatbot_flows/       # end-to-end conversation testing
├── utils/               # llm_client · evaluator · fixtures
├── reports/             # HTML dashboard + generator
├── docs/                # TEST_STRATEGY.md · METRICS.md
├── .github/workflows/   # tiered CI with nightly drift run
├── conftest.py          # skip-if-unconfigured fixtures
└── pytest.ini           # markers, suite config
```

---

## Status / roadmap

Honest about what's stubbed (every file carries at least one genuine `TODO`). The
highest-value next steps:

- **Model-graded eval** for hallucination + nuanced quality (a judge model),
  replacing the keyword-based uncertainty detector. Deferred for API cost and
  judge-bias-validation reasons, not because it's hard.
- **Indirect/second-order prompt injection** (malicious instructions inside a
  document the bot summarises) — the attack that actually bites RAG systems.
- **NLI-based contradiction detection** in the consistency suite, replacing the
  embedding-distance heuristic.
- **Wire the printed metrics into `results.json`** so the dashboard reflects real
  runs automatically (the integration seam is marked in the CI workflow).
