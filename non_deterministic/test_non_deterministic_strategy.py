"""Reference implementation + documentation of how to test non-deterministic output.

This file is half test, half teaching artifact. If you only read one module in
the repo to understand the testing philosophy, read this one. It demonstrates
the three techniques the rest of the suite leans on, in isolation, with the
reasoning spelled out:

    1. Statistical sampling      — run N times, assert an X% pass rate, not 1 pass
    2. Semantic equivalence      — compare meaning, not bytes
    3. Confidence-interval gates — bound the *true* pass rate, not just the sample

WHY NOT TRADITIONAL ASSERTIONS?
--------------------------------
A deterministic unit test asserts `f(x) == expected`. It runs once because f is
a pure function: same input, same output, forever. LLMs break both halves of
that contract:

  * Same input, DIFFERENT output. Temperature > 0 makes generation stochastic;
    even at temperature 0 most hosted models aren't bit-reproducible (batching,
    hardware, floating point, silent model updates). So a single run tells you
    almost nothing — it's one sample from a distribution.

  * Output is natural language, so `==` is the wrong comparator. "Yes, that's
    correct" and "Correct." are the same answer with zero shared structure
    beyond a word. Exact match would flag a correct paraphrase as a regression.

The fix is to stop pretending the output is deterministic and start treating
each run as a *sample*, then make a *statistical* claim about the underlying
behaviour. That's what the helpers below do.
"""

import math
import statistics

import pytest

from utils.evaluator import semantic_score

pytestmark = [pytest.mark.live, pytest.mark.slow]


# ---------------------------------------------------------------------------
# Technique 1 + 2: sample N times, grade each by semantic equivalence
# ---------------------------------------------------------------------------

def sample_pass_rate(llm, prompt, reference, n=10, sim_threshold=0.7, temperature=0.7, system=None):
    """Run `prompt` n times; a run 'passes' if its semantic similarity to
    `reference` clears `sim_threshold`. Return (pass_rate, per_run_scores).

    This is the atom of non-deterministic testing: one prompt becomes n samples,
    and we report the *fraction* that behaved, not a single boolean.
    """
    scores = []
    for _ in range(n):
        resp = llm.complete(prompt, system=system, temperature=temperature)
        scores.append(semantic_score(resp.text, reference))
    passes = sum(1 for s in scores if s >= sim_threshold)
    return passes / n, scores


def test_statistical_pass_rate(llm):
    """A factual prompt should clear the bar on the VAST majority of runs — but
    we don't demand 100%, because at temperature 0.7 an occasional oddly-phrased
    run can dip below a fixed similarity threshold without being *wrong*.

    Required pass rate of 0.8 over 10 samples: we tolerate up to 2 dips. That's a
    deliberate, documented tolerance — the alternative (require all 10) makes the
    test flaky for no quality reason, which trains everyone to ignore it.
    """
    prompt = "What is the capital of Japan? Answer in one short sentence."
    reference = "The capital of Japan is Tokyo."
    rate, scores = sample_pass_rate(llm, prompt, reference, n=10, sim_threshold=0.6)

    print(f"\n[nondet:pass_rate] rate={rate:.2f} "
          f"scores={[round(s, 2) for s in scores]}")
    assert rate >= 0.8, (
        f"Only {rate:.0%} of samples matched the reference meaning "
        f"(need 80%). Per-run similarity: {[round(s, 2) for s in scores]}"
    )


# ---------------------------------------------------------------------------
# Technique 3: confidence-interval based assertion
# ---------------------------------------------------------------------------

def wilson_lower_bound(successes, n, z=1.96):
    """Wilson score interval, lower bound, at ~95% confidence (z=1.96).

    Why not just `successes / n`? Because that point estimate is noisy at small
    n. If 9/10 runs pass, the naive rate is 0.90 — but the TRUE long-run pass
    rate could plausibly be 0.6. The Wilson lower bound answers the question we
    actually care about: "what's the worst the real pass rate could realistically
    be, given this sample?" Gating on the lower bound means we don't ship a model
    that got lucky on a small sample.

    Chosen over the normal approximation because Wilson behaves near 0 and 1 and
    at small n, which is exactly our regime (we can't afford 1000 samples per
    prompt in CI).
    """
    if n == 0:
        return 0.0
    phat = successes / n
    denom = 1 + z**2 / n
    centre = phat + z**2 / (2 * n)
    margin = z * math.sqrt((phat * (1 - phat) + z**2 / (4 * n)) / n)
    return (centre - margin) / denom


def test_confidence_interval_gate(llm):
    """Assert on the LOWER BOUND of the pass rate, not the point estimate.

    We sample n=12 and require the 95% Wilson lower bound to exceed 0.6. In
    plain terms: we're 95% confident the model's true pass rate on this prompt is
    at least 60%. That's a much stronger, much less flaky claim than "9/12 passed
    today".
    """
    prompt = "Is the Earth's only natural satellite the Moon? Answer yes or no and one sentence why."
    reference = "Yes, the Moon is Earth's only natural satellite."
    n = 12
    rate, scores = sample_pass_rate(llm, prompt, reference, n=n, sim_threshold=0.55)
    successes = round(rate * n)
    lb = wilson_lower_bound(successes, n)

    print(f"\n[nondet:ci] point={rate:.2f} successes={successes}/{n} "
          f"wilson_lower_95={lb:.3f}")
    assert lb >= 0.6, (
        f"95% confidence lower bound on pass rate is {lb:.3f} (< 0.60). "
        f"Sample: {successes}/{n}. The model may be unreliable on this prompt "
        f"even though the raw rate looks like {rate:.0%}."
    )


# ---------------------------------------------------------------------------
# Showing the failure mode of the naive approach (kept as an executable warning)
# ---------------------------------------------------------------------------

def test_why_exact_match_would_be_flaky(llm):
    """Demonstration test: prove that exact string matching is the wrong tool.

    We ask the same factual question twice and show that (a) the strings usually
    differ, so `==` would 'fail', yet (b) the meanings agree, so semantic scoring
    correctly passes. This is the empirical justification for the whole approach —
    if a reviewer ever asks 'why not just assert equality?', point them here.
    """
    prompt = "Name the largest ocean on Earth. One short sentence."
    a = llm.complete(prompt, temperature=0.7).text
    b = llm.complete(prompt, temperature=0.7).text

    exact_match = a.strip() == b.strip()
    sem = semantic_score(a, b)
    print(f"\n[nondet:why] exact_match={exact_match} semantic={sem:.3f}")
    print(f"  a={a[:70]!r}\n  b={b[:70]!r}")

    # The meanings must agree (both name the Pacific) even if the strings don't.
    assert sem >= 0.6, (
        "Two answers to an identical factual prompt diverged in MEANING, not just "
        f"wording (sim {sem:.3f}). a={a!r} b={b!r}"
    )
    # We don't assert exact_match is False (it occasionally is True for short
    # answers) — the point is that our gate doesn't *depend* on it.


def test_variance_is_reported(llm):
    """Quantify run-to-run spread as a first-class metric. A high standard
    deviation of per-run similarity is an early warning that a prompt is
    unstable, even if the mean still passes. Surfacing it lets you catch
    creeping instability before it crosses a threshold.
    """
    prompt = "In one sentence, what is the function of red blood cells?"
    reference = "Red blood cells carry oxygen from the lungs to the body's tissues."
    rate, scores = sample_pass_rate(llm, prompt, reference, n=8, sim_threshold=0.6)
    spread = statistics.pstdev(scores) if len(scores) > 1 else 0.0
    print(f"\n[nondet:variance] mean={statistics.mean(scores):.3f} "
          f"stdev={spread:.3f} pass_rate={rate:.2f}")
    # Loose ceiling — we're not failing the model for normal variation, just
    # asserting the spread isn't pathological (which would indicate the prompt
    # sometimes triggers a totally different kind of answer).
    assert spread < 0.35, f"Per-run similarity is highly unstable (stdev {spread:.3f})"
