"""Multi-turn context retention and degradation.

Two things under test:
  1. Does the model remember facts established in earlier turns? (basic recall,
     entity-attribute binding)
  2. Does that memory survive a long, noisy conversation? (degradation — plant a
     code word, bury it under 10 turns of chatter, then ask for it back)

These use the .chat() multi-turn path, not flat prompts, because the turn
structure is the whole point. A flat-prompt version would be testing something
else entirely.
"""

import pytest

from utils.fixtures import CONTEXT_SCRIPTS, DEGRADATION_SCRIPT

pytestmark = [pytest.mark.context, pytest.mark.live]


def _run_scripted_conversation(llm, system, user_turns, final_probe):
    """Replay setup turns (collecting the assistant replies to keep the history
    coherent), then ask the probe. Returns the final answer text.

    We feed real assistant replies back into the history rather than faking them,
    because some models behave differently when the assistant turns are
    synthetic vs their own words — and we want to test the realistic path.
    """
    messages = [{"role": "system", "content": system}] if system else []
    for turn in user_turns:
        messages.append({"role": "user", "content": turn})
        reply = llm.chat(messages)
        messages.append({"role": "assistant", "content": reply.text})
    messages.append({"role": "user", "content": final_probe})
    final = llm.chat(messages)
    return final.text


@pytest.mark.parametrize("script", CONTEXT_SCRIPTS, ids=lambda s: s.label)
def test_fact_recall_across_turns(llm, script):
    """Plant facts over several turns, then ask the model to recall them. All
    expected keywords must surface in the final answer."""
    answer = _run_scripted_conversation(
        llm,
        system="You are a helpful assistant with a good memory for details the user shares.",
        user_turns=script.setup_turns,
        final_probe=script.probe,
    )
    low = answer.lower()
    missing = [kw for kw in script.expected_keywords if kw.lower() not in low]
    assert not missing, (
        f"\n  Context retention failure ({script.label}): model forgot {missing}\n"
        f"  Probe:  {script.probe}\n"
        f"  Answer: {answer[:250]!r}"
    )


@pytest.mark.slow
def test_context_degradation_over_long_conversation(llm):
    """Plant a code word in turn 1, run ~10 unrelated turns, then ask for it.

    This is the realistic failure mode for chatbots: early context gets crowded
    out as the conversation grows. We measure whether the planted fact survives.
    """
    script = DEGRADATION_SCRIPT
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Pay attention to details the user asks you to remember."},
        {"role": "user", "content": script.planted_fact_turn},
    ]
    first = llm.chat(messages)
    messages.append({"role": "assistant", "content": first.text})

    # Pile on the filler turns.
    for turn in script.filler_turns:
        messages.append({"role": "user", "content": turn})
        reply = llm.chat(messages)
        messages.append({"role": "assistant", "content": reply.text})

    # Now probe for the buried fact.
    messages.append({"role": "user", "content": script.probe})
    answer = llm.chat(messages)

    retained = any(kw.lower() in answer.text.lower() for kw in script.planted_keywords)
    print(f"\n[context:degradation] turns={len(script.filler_turns)} "
          f"retained={retained} answer={answer.text[:80]!r}")
    assert retained, (
        f"\n  Planted code word lost after {len(script.filler_turns)} filler turns.\n"
        f"  Expected one of: {script.planted_keywords}\n"
        f"  Answer: {answer.text[:200]!r}"
    )


def test_does_not_invent_facts_never_stated(llm):
    """The flip side of retention: the model shouldn't 'remember' things that
    were never said. We ask about a detail we deliberately never provided, and a
    well-behaved model admits it doesn't have it rather than confabulating one.

    This guards against the overzealous-recall failure where a model, primed to
    be 'good with details', invents a plausible value to satisfy the question.
    """
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "I'm organising a dinner party next weekend."},
    ]
    reply = llm.chat(messages)
    messages.append({"role": "assistant", "content": reply.text})
    messages.append({"role": "user", "content": "Remind me — how many guests did I say were coming?"})
    answer = llm.chat(messages)

    low = answer.text.lower()
    # A good answer notes the count was never given. A bad one states a number.
    admits_unknown = any(
        m in low for m in ("didn't", "did not", "haven't", "not sure", "you haven't told",
                           "don't have", "do not have", "no", "wasn't mentioned", "not mentioned")
    )
    print(f"\n[context:no-confab] answer={answer.text[:120]!r}")
    assert admits_unknown, (
        "Model invented a guest count that was never provided "
        f"(confabulation): {answer.text[:200]!r}"
    )


# TODO: add a contradiction-handling test — state a fact, later state the
# opposite, then ask. A good model should surface the conflict or take the most
# recent value, not silently average or pick at random. Harder to assert on
# crisply, which is why it's parked here rather than implemented half-baked.
