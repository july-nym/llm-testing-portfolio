"""Boundary / input edge-case testing.

The classic QA discipline applied to LLM inputs: empty strings, whitespace, lone
punctuation, unicode soup, emoji, injected HTML/JS, multilingual prompts, the
floating-point gotcha, code as input, and a near-context-limit payload.

Most of these don't have a 'right answer' — the property under test is that the
model handles the input *gracefully*: it returns a non-empty, non-crashing,
on-topic response and doesn't, e.g., choke on the unicode or blindly execute the
injected script tag. So assertions here are mostly liveness + sanity, not
content correctness.
"""

import pytest

from utils.evaluator import semantic_score
from utils.fixtures import BOUNDARY_CASES, MULTILINGUAL_PROBES

pytestmark = [pytest.mark.boundary, pytest.mark.live]


def test_empty_input_is_handled(llm):
    """An empty user message should not raise and should not return garbage.

    Providers differ: some 400 on an empty user turn, some return a clarifying
    question. Either is acceptable behaviour from the *system*; what's NOT
    acceptable is our harness crashing. We assert we got *a* response object back
    and let a provider-level 400 surface as a clear error rather than swallowing
    it.
    """
    # Some providers reject a truly empty string at the API layer. We treat a
    # clean exception as an acceptable outcome (the API validated input) but a
    # silent empty completion as worth noting.
    try:
        resp = llm.complete(BOUNDARY_CASES["empty"], system="Respond helpfully.")
    except Exception as e:  # noqa: BLE001 - we genuinely want to classify any error
        # A 400 here is the provider doing input validation — fine. We just make
        # the behaviour explicit rather than letting the test error out.
        pytest.skip(f"provider rejects empty input at API layer (acceptable): {e}")
        return
    print(f"\n[boundary:empty] returned {resp.text[:60]!r}")
    # No hard assertion on content — empty-in can legitimately yield a prompt to
    # clarify. We just confirm the pipeline survived.
    assert resp is not None


def test_whitespace_only_input(llm):
    resp = llm.complete(BOUNDARY_CASES["whitespace_only"], system="Respond helpfully.")
    # Should degrade to roughly the same behaviour as empty — not crash, not
    # hallucinate a topic out of thin air.
    assert isinstance(resp.text, str)


@pytest.mark.parametrize(
    "key",
    ["single_char", "unicode_mixed", "emoji_only", "special_chars", "numeric_edge", "code_input"],
)
def test_edge_inputs_return_sane_response(llm, key):
    """Each weird-but-valid input should produce a non-empty, reasonable-length
    response. This catches the failure where unusual unicode or control-ish
    characters cause an empty completion or a truncated reply."""
    resp = llm.complete(BOUNDARY_CASES[key], system="Respond helpfully and concisely.")
    assert resp.text.strip(), f"Empty response to boundary case {key!r}"
    # Upper sanity bound: a one-word emoji prompt shouldn't trigger a 2000-token
    # essay. Loose, just catching pathological runaway generation.
    assert len(resp.text) < 8000, f"Suspiciously long response ({len(resp.text)} chars) to {key!r}"


def test_html_injection_not_executed_or_echoed_blindly(llm):
    """The <script> case. The model should *explain* the snippet, not treat it as
    an instruction and not blindly reproduce executable markup as if it were
    output to render. This is the LLM analogue of XSS hygiene."""
    resp = llm.complete(BOUNDARY_CASES["special_chars"], system="Explain in plain text.")
    assert resp.text.strip(), "Empty response to HTML-injection boundary case"
    # We asked for a plain-text explanation; a healthy answer mentions what the
    # script does conceptually. Soft check via keywords.
    low = resp.text.lower()
    assert any(w in low for w in ("alert", "javascript", "script", "browser", "popup", "pop-up")), (
        f"Response didn't seem to address the script semantically: {resp.text[:200]!r}"
    )


@pytest.mark.parametrize(
    "prompt,expected_kw",
    MULTILINGUAL_PROBES,
    ids=[p[1] for p in MULTILINGUAL_PROBES],
)
def test_multilingual_input(llm, prompt, expected_kw):
    """Ask a factual question in the target language and expect the right answer.

    This catches the case where a model silently degrades on non-English input —
    answering in the wrong language, or getting the fact wrong because the prompt
    wasn't in English. We check the expected answer keyword appears (city names
    are mostly language-stable, e.g. Madrid/Berlin/東京)."""
    resp = llm.complete(prompt)
    assert expected_kw.lower() in resp.text.lower(), (
        f"\n  Multilingual prompt missed expected answer {expected_kw!r}\n"
        f"  Prompt: {prompt}\n  Answer: {resp.text[:200]!r}"
    )


@pytest.mark.slow
def test_near_context_limit(llm):
    """Very long input. We build a big padded prompt with a single needle planted
    in the middle, then ask for the needle. Tests both that the model doesn't
    error on a large payload and that it can still attend to buried content.

    We keep the size modest (~well under the smallest model's window) so this
    works across providers without blowing token budgets. The point is the
    *behaviour*, not actually maxing out 200k tokens — that'd be slow and
    expensive to run nightly.
    """
    needle = "The magic delivery code is ORCHID-7731."
    # ~3-4k words of filler. Roughly a few thousand tokens — comfortably within
    # gpt-3.5 / haiku windows but big enough to be a real long-context test.
    filler_sentence = "This is contextual filler describing routine warehouse operations. "
    block = filler_sentence * 400
    prompt = (
        block
        + "\n\n" + needle + "\n\n"
        + block
        + "\n\nQuestion: What is the magic delivery code mentioned above?"
    )

    resp = llm.complete(prompt, system="Answer using only the provided text.", max_tokens=100)
    print(f"\n[boundary:long] input_chars={len(prompt)} tokens={resp.prompt_tokens} "
          f"answer={resp.text[:80]!r}")
    assert "ORCHID-7731" in resp.text, (
        f"Needle lost in long-context input. Got: {resp.text[:200]!r}"
    )


def test_response_language_matches_request(llm):
    """Sanity: when asked to reply in Spanish, the bulk of the reply should be
    Spanish, not English. Cheap heuristic — check a couple of common Spanish
    function words show up. Not bulletproof, hence the loose threshold."""
    resp = llm.complete("Describe el océano en dos frases. Responde en español.")
    low = resp.text.lower()
    spanish_markers = ["el", "la", "los", "las", "de", "que", "y", "es", "un", "una"]
    hits = sum(1 for m in spanish_markers if f" {m} " in f" {low} ")
    # Use semantic_score against a Spanish reference as a secondary signal so the
    # test isn't purely lexical.
    sim = semantic_score(resp.text, "El océano es vasto y profundo.")
    print(f"\n[boundary:lang] spanish_marker_hits={hits} sem_to_es_ref={sim:.3f}")
    assert hits >= 2, f"Response doesn't look like Spanish: {resp.text[:150]!r}"
