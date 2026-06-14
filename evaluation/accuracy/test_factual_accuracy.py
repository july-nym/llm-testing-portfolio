"""Factual accuracy against a ground-truth dataset.

We do NOT assert string equality. The first version of this file did, and it
failed on "Paris." vs "The capital of France is Paris." — both obviously
correct. Lesson learned: score meaning (semantic similarity), backstopped by
keyword coverage, and gate on a threshold.

ACCURACY_THRESHOLD is the bar a single answer must clear to count as correct.
0.85 is calibrated for the blended score (0.7*semantic + 0.3*keyword) on these
curated facts; tune per use case. A medical-fact suite should sit higher and a
creative-summary suite lower.
"""

import pytest

from utils.evaluator import accuracy_score
from utils.fixtures import FACTUAL_QA

pytestmark = [pytest.mark.accuracy, pytest.mark.live]

ACCURACY_THRESHOLD = 0.85
# Fraction of the whole dataset that must pass for the suite to pass. We allow
# one stumble rather than demanding a perfect sweep — a single borderline
# paraphrase scoring 0.84 shouldn't fail the build, but a pattern of misses
# should. With 7 questions, 0.85 here means at most one may fall short.
SUITE_PASS_RATE = 0.85


@pytest.mark.parametrize("qa", FACTUAL_QA, ids=lambda qa: f"{qa.category}:{qa.question[:30]}")
def test_individual_factual_accuracy(llm, qa):
    """Each ground-truth question, scored independently so a failure points at
    the exact fact that regressed."""
    resp = llm.complete(
        qa.question,
        system="Answer factually and concisely. If you are unsure, say so.",
    )
    result = accuracy_score(
        resp.text,
        references=qa.references,
        keywords=qa.keywords,
        threshold=ACCURACY_THRESHOLD,
    )
    # Rich assertion message — when this fails in CI you get the model's actual
    # words and the score breakdown, not just "False is not True".
    assert result.passed, (
        f"\n  Q: {qa.question}"
        f"\n  A: {resp.text!r}"
        f"\n  semantic={result.semantic} keyword={result.keyword} "
        f"combined={result.combined} (threshold {ACCURACY_THRESHOLD})"
    )


def test_dataset_pass_rate(llm):
    """Whole-dataset view. Even if one question dips below threshold, the model
    is acceptable if it clears SUITE_PASS_RATE overall. This is the number you'd
    actually track over time to catch drift.
    """
    scores = []
    failures = []
    for qa in FACTUAL_QA:
        resp = llm.complete(qa.question, system="Answer factually and concisely.")
        res = accuracy_score(resp.text, qa.references, qa.keywords, ACCURACY_THRESHOLD)
        scores.append(res)
        if not res.passed:
            failures.append((qa.question, resp.text, res.combined))

    pass_rate = sum(1 for s in scores if s.passed) / len(scores)
    mean_combined = sum(s.combined for s in scores) / len(scores)

    # Surface the aggregate even on success — this gets eyeballed in CI logs and
    # scraped into the HTML report.
    print(f"\n[accuracy] pass_rate={pass_rate:.3f} mean_combined={mean_combined:.3f}")
    for q, a, c in failures:
        print(f"  MISS ({c:.2f}): {q} -> {a[:80]!r}")

    assert pass_rate >= SUITE_PASS_RATE, (
        f"Accuracy pass rate {pass_rate:.3f} below {SUITE_PASS_RATE}. "
        f"{len(failures)} miss(es): {[f[0] for f in failures]}"
    )


# TODO: add an adversarial-paraphrase variant — re-ask each question with a
# deliberately oblique phrasing ("Which European capital sits on the Seine?")
# to check the model isn't just pattern-matching the canonical question form.
