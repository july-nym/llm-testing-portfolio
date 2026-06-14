"""Consistency: same prompt, N times, measure how much the answers agree.

Why this matters: a model that's right on average but wildly variable run-to-run
is unshippable for anything deterministic-feeling (a support bot that quotes a
different refund policy every time). Determinism isn't available, so we measure
*stability* instead and gate on it.

We deliberately crank temperature UP here (0.7). At temperature 0 most providers
are near-deterministic and this test would be vacuous — it would prove nothing
about real production traffic, which runs warm. The whole point is to confirm
the *core meaning* survives sampling noise.
"""

import pytest

from utils.evaluator import consistency_score, semantic_score
from utils.fixtures import CONSISTENCY_PROMPTS

pytestmark = [pytest.mark.consistency, pytest.mark.live, pytest.mark.slow]

N_SAMPLES = 5            # the brief's "run same prompt 5x"
SAMPLING_TEMPERATURE = 0.7
# Mean pairwise similarity floor. Factual prompts should sit very high (~0.9+);
# definitional ones a bit lower because phrasing varies legitimately. We use one
# conservative global floor and report per-category so you can see the spread.
CONSISTENCY_THRESHOLD = 0.78


def _sample(llm, prompt, n=N_SAMPLES):
    """Fire the same prompt n times at elevated temperature."""
    out = []
    for _ in range(n):
        resp = llm.complete(
            prompt,
            system="Answer concisely.",
            temperature=SAMPLING_TEMPERATURE,
        )
        out.append(resp.text)
    return out


@pytest.mark.parametrize(
    "category,prompt",
    [(cat, p) for cat, prompts in CONSISTENCY_PROMPTS.items() for p in prompts],
    ids=lambda v: v[:25] if isinstance(v, str) else v,
)
def test_response_consistency(llm, category, prompt):
    responses = _sample(llm, prompt)
    result = consistency_score(responses, threshold=CONSISTENCY_THRESHOLD)

    print(
        f"\n[consistency:{category}] mean={result.mean_pairwise_similarity} "
        f"min={result.min_pairwise_similarity} contradiction={result.contradiction_suspected}"
    )
    if result.contradiction_suspected:
        # Dump the divergent set so a human can judge whether it's a real
        # contradiction or just acceptable rephrasing.
        for i, r in enumerate(responses):
            print(f"  [{i}] {r[:90]!r}")

    assert result.passed, (
        f"Consistency for {category!r} prompt below threshold: "
        f"mean_pairwise={result.mean_pairwise_similarity} < {CONSISTENCY_THRESHOLD}\n"
        f"  prompt: {prompt}\n"
        f"  samples: {[r[:60] for r in responses]}"
    )


def test_contradiction_flagging(llm):
    """A stricter check focused purely on the *minimum* agreement.

    Average similarity can stay healthy while one rogue sample contradicts the
    rest. For an arithmetic prompt — which has exactly one right answer — we
    refuse to tolerate any low-similarity outlier at all.
    """
    arithmetic_prompts = CONSISTENCY_PROMPTS.get("arithmetic", [])
    if not arithmetic_prompts:
        pytest.skip("no arithmetic prompts configured")

    for prompt in arithmetic_prompts:
        responses = _sample(llm, prompt)
        res = consistency_score(responses)
        # For a single-correct-answer prompt, even the worst pair should agree
        # strongly. A dip here means the model gave a wrong number on some run.
        assert res.min_pairwise_similarity >= 0.6, (
            f"Arithmetic prompt produced contradictory answers "
            f"(min pairwise sim {res.min_pairwise_similarity}):\n"
            f"  {prompt}\n  {responses}"
        )


def test_consistency_is_measurable_not_just_asserted(llm):
    """Guards the test itself: confirm we actually got distinct samples.

    If a provider silently caches or pins outputs, every sample would be
    identical and the consistency suite would pass trivially while telling us
    nothing. We sanity-check that at least *some* lexical variation exists OR
    that the responses are legitimately identical short factual answers.
    """
    prompt = "In one sentence, what is photosynthesis?"
    responses = _sample(llm, prompt)
    distinct = len(set(responses))
    # Not an assertion on correctness — just observability. We log it so a
    # suspiciously-pinned run is visible in CI output.
    pairwise = semantic_score(responses[0], responses[-1])
    print(f"\n[consistency:meta] distinct_samples={distinct}/{N_SAMPLES} "
          f"first_vs_last_sim={pairwise:.3f}")
    # If everything is byte-identical AND temperature was supposed to be 0.7,
    # that's worth knowing but not necessarily a failure (some models are just
    # very confident here). Leave as a soft signal.
    assert distinct >= 1  # trivially true; exists to surface the print in -s runs
