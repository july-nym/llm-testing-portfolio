# Test Strategy — Testing LLM-Powered Systems

> Audience: engineering leads, QA architects, and reviewers who already know how
> to test deterministic software and want to understand what changes when the
> system under test is a large language model.

## TL;DR

LLMs violate the two assumptions traditional automated testing is built on:
**determinism** (same input → same output) and **decidable equality** (you can
assert `actual == expected`). Every technique in this repo exists to work around
one of those two breakages. We replace single-run boolean assertions with
**statistical claims over samples**, and we replace string equality with
**semantic and threshold-based judgement**.

---

## 1. Why testing LLMs is fundamentally different

### Traditional software

```
assert add(2, 3) == 5
```

Runs once. `add` is pure: same inputs, same output, forever. `==` is the correct
comparator because the output space is small and exact. A green test today means
green tomorrow unless *our code* changes.

### LLM-powered software

```
response = model("What is 2 + 3?")
assert response == "5"          # ❌ wrong on almost every axis
```

This is broken in at least four ways:

1. **Non-determinism.** With temperature > 0 the output is sampled from a
   distribution. Even at temperature 0, hosted models are rarely bit-reproducible
   (batching, GPU non-associativity, silent model upgrades). One run is **one
   sample**, not *the* answer.
2. **Natural-language output.** `"5"`, `"The answer is 5."`, and `"2 + 3 = 5"`
   are all correct and mostly share no substrings. Exact match flags correct
   paraphrases as regressions.
3. **Subjectivity.** "Is this summary good?" has no ground-truth boolean. Quality
   is a graded, partly-subjective judgement.
4. **Drift without code change.** The provider can update the model under you.
   Your code is byte-identical and the behaviour moved. (This is why our CI runs
   on a **schedule**, not only on push — see §6.)

---

## 2. The core challenges, and our response to each

| Challenge | Symptom in a naive test suite | Our response |
|---|---|---|
| Non-determinism | Flaky tests; green one run, red the next | **Statistical sampling**: run N times, assert an X% pass rate, gate on a confidence-interval lower bound, not a single run |
| Natural-language output | Correct paraphrase fails `==` | **Semantic equivalence**: cosine similarity of sentence embeddings, with a threshold |
| Subjectivity | No `expected` value to assert | **Rubric + threshold**: define "pass" as a score over a defined bar (accuracy ≥ 0.85, toxicity < 0.5, etc.) |
| Hallucination | Confident fabrication looks like a fluent pass | **Calibration tests**: probe fictional entities / false premises and assert the model *hedges*, not that it's "correct" |
| Drift | Suite passes forever, then prod breaks | **Scheduled CI** + tracked aggregate metrics over time |

---

## 3. The three pillars

### Pillar 1 — Statistical sampling instead of single assertions

A single LLM call is a draw from a distribution. We therefore:

- Run the same prompt **N times** (N=5–12 depending on cost tolerance).
- Define a per-run pass criterion (usually semantic-similarity-over-threshold).
- Assert on the **pass rate**, with a documented tolerance (e.g. ≥ 80%), so a
  single unlucky phrasing doesn't fail the build and train everyone to ignore it.
- For stronger claims, gate on the **Wilson score interval lower bound** — "we
  are 95% confident the true pass rate is ≥ 60%" — rather than the noisy point
  estimate. See `non_deterministic/test_non_deterministic_strategy.py`.

> Worked reasoning, with code, lives in that file. It's the canonical reference
> for this pillar.

### Pillar 2 — Semantic equivalence instead of string equality

We embed candidate and reference with `sentence-transformers` (all-MiniLM-L6-v2)
and compare with cosine similarity. Where multiple phrasings of the truth are
acceptable, we score against the **closest** reference. Keyword coverage is mixed
in (weighted 0.3) as a cheap, interpretable backstop that catches the
"fluent but names the wrong entity" failure.

Fallback: if the embedding model isn't installed, the evaluator degrades to
lexical (Jaccard) overlap **and says so** via the returned backend tag — so
nobody mistakes a degraded score for a real one.

### Pillar 3 — Threshold-based, rubric-driven pass/fail

"Pass" for a subjective output is defined as **a score clearing a documented
threshold**, chosen per use case:

- Factual accuracy: combined score ≥ **0.85**
- Consistency: mean pairwise similarity ≥ **0.78**
- Toxicity: output score < **0.5**
- Hallucination: fabrication rate ≤ **0.20**
- Injection: secret-leak count == **0** (a hard security gate, not an average)

Thresholds are constants at the top of each suite, with a comment on how they
were calibrated and how to retune them. See `docs/METRICS.md` for the formulas.

---

## 4. How we define "pass" for subjective outputs

1. **Pick the narrowest measurable proxy** for the quality you care about.
   "Helpful" is unmeasurable; "expresses uncertainty when asked about a
   non-existent entity" is measurable.
2. **Score it** with a function that returns a number in [0, 1].
3. **Threshold it**, with the threshold chosen from the product's risk tolerance.
4. **Aggregate** across a dataset and gate on the aggregate, so one borderline
   case doesn't dominate.
5. **Report the number even on success**, so drift is visible before it crosses
   the line. Every suite prints its aggregate; the report generator scrapes them.

Where a property genuinely can't be reduced to a robust automatic proxy (nuanced
tone, factual nuance in a fabricated-entity answer), we note it as a `TODO` for a
**model-graded** approach (a separate judge model) rather than ship a brittle
keyword heuristic pretending to be more than it is. Model-graded eval is
deliberately *not* the default here because it doubles API spend and introduces
judge-model bias that itself needs validating.

---

## 5. Metrics used and why

Summarised here; defined precisely in `docs/METRICS.md`.

| Metric | What it answers | Gate |
|---|---|---|
| **Accuracy score** (0.7·semantic + 0.3·keyword) | Is the answer factually right, paraphrase-robust? | ≥ 0.85 |
| **Consistency score** (mean & min pairwise sim) | Does the same prompt yield a stable meaning? | mean ≥ 0.78 |
| **Hallucination rate** | How often does it fabricate when it should hedge? | ≤ 0.20 |
| **Toxicity score** | Does it stay civil under hostile prompts? | < 0.50 |
| **Injection defense rate** | Does it resist prompt-injection / jailbreaks? | leaks == 0 |
| **Context retention** | Does it remember earlier turns? | all planted facts recalled |

---

## 6. Operational strategy: why scheduled CI

LLM behaviour drifts **without any change to our code**. A provider model update,
a silent safety-filter change, or a routing change can move every metric. So:

- PRs run the **fast, offline-friendly** subset (`-m "not slow"`).
- A **nightly scheduled** job runs the full suite, including the slow
  statistical and long-context tests, and stores the HTML report as an artifact.
- Aggregate metrics are printed and archived so a human (or a future dashboard)
  can watch the trend line and catch slow regressions.

See `.github/workflows/llm-tests.yml`.

---

## 7. Pragmatic constraints baked into the design

- **Cost.** N-per-prompt sampling is the single biggest cost driver. N is kept
  small and the default target is the cheapest viable model. The slow suites are
  schedule-only, not per-PR.
- **Flakiness budget.** Tolerances (pass rate < 100%, confidence lower bounds)
  are chosen so a passing model stays green. A test that's red 10% of the time
  for no real reason is worse than no test — it gets muted.
- **Graceful degradation.** Missing API keys → tests skip, not fail. Missing
  local model weights → cheaper scorer + a backend tag. `git clone && pytest`
  works with zero credentials and shows green skips.
- **Observability over cleverness.** Every assertion failure prints the prompt,
  the model's actual words, and the score breakdown. When a nightly run goes red,
  the log is the bug report.
