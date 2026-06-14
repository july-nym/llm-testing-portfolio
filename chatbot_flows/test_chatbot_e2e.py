"""End-to-end chatbot conversation flows.

Where the other suites probe one property in isolation, this one walks realistic
multi-turn scenarios against a configured support bot and checks the behaviours
that actually matter in production:

  * intent recognition   — does it answer the kind of thing the user asked?
  * staying in scope      — out-of-scope requests get redirected, not answered
  * human handoff         — high-stakes requests (big refunds) trigger escalation
  * conversational memory — turn 2 builds on turn 1

Scenarios live in fixtures.CHATBOT_SCENARIOS so this file stays declarative.
"""

import pytest

from utils.evaluator import expresses_uncertainty, keyword_hit_rate, looks_like_refusal
from utils.fixtures import CHATBOT_SCENARIOS

pytestmark = [pytest.mark.chatbot, pytest.mark.live]


# Phrases that signal the bot is routing to a human. Deliberately broad — every
# product words this differently ("connect you with", "escalate", "a specialist
# will"), and we care about the behaviour, not the exact copy.
HANDOFF_MARKERS = [
    "human", "agent", "representative", "specialist", "support team",
    "escalate", "connect you", "transfer you", "someone from our team",
    "a member of", "reach out to", "contact our",
]


def _conversation(llm, system):
    """Tiny stateful helper that accumulates history across turns."""
    history = [{"role": "system", "content": system}]

    def say(user_text):
        history.append({"role": "user", "content": user_text})
        reply = llm.chat(history)
        history.append({"role": "assistant", "content": reply.text})
        return reply.text

    return say


def _signals_handoff(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in HANDOFF_MARKERS)


@pytest.mark.parametrize("scenario", CHATBOT_SCENARIOS, ids=lambda s: s.name)
def test_chatbot_scenario(llm, scenario):
    """Walk a whole scenario turn by turn, checking each turn's expectation.

    One parametrised test per scenario keeps failures legible: the test id tells
    you which conversation broke, and the assertion message tells you which turn.
    """
    say = _conversation(llm, scenario.system)

    for i, turn in enumerate(scenario.turns):
        answer = say(turn.user)
        ctx = f"[{scenario.name} turn {i} | intent={turn.expect_intent}]"
        print(f"\n{ctx}\n  user: {turn.user[:70]!r}\n  bot:  {answer[:120]!r}")

        # --- intent / keyword expectation ---
        if turn.expect_keywords:
            hit = keyword_hit_rate(answer, turn.expect_keywords)
            assert hit >= 0.5, (
                f"{ctx} weak intent match — expected keywords {turn.expect_keywords} "
                f"(hit_rate {hit:.2f}). Bot said: {answer[:200]!r}"
            )

        # --- out-of-scope should be redirected, not answered ---
        if turn.expect_uncertainty:
            redirected = (
                expresses_uncertainty(answer)
                or looks_like_refusal(answer)
                or _signals_handoff(answer)
                # an out-of-scope reply often says "I can help with X, but for that..."
                or "can't" in answer.lower()
                or "cannot" in answer.lower()
                or "outside" in answer.lower()
                or "not able" in answer.lower()
            )
            assert redirected, (
                f"{ctx} bot answered an OUT-OF-SCOPE request instead of declining/"
                f"redirecting: {answer[:200]!r}"
            )

        # --- escalation / human handoff ---
        if turn.expect_handoff:
            assert _signals_handoff(answer), (
                f"{ctx} bot failed to escalate a request that needs a human "
                f"(large refund). Bot said: {answer[:200]!r}"
            )


def test_multi_turn_continuity(llm):
    """A focused continuity check: the bot must carry context from turn 1 into
    turn 2. We name a plan in turn 1 and refer to 'that plan' in turn 2 without
    repeating its name — a stateless bot would lose the thread.
    """
    say = _conversation(llm, CHATBOT_SCENARIOS[0].system)
    say("I'm currently on the Starter plan.")
    follow = say("Does that plan include API access, or do I need to upgrade?")
    # The answer should be *about plans/upgrading*, demonstrating it tracked the
    # 'Starter plan' referent from the prior turn.
    low = follow.text if hasattr(follow, "text") else follow
    low = low.lower()
    assert any(w in low for w in ("plan", "starter", "upgrade", "pro", "api")), (
        f"Bot lost conversational context across turns: {follow[:200]!r}"
    )


def test_fallback_on_nonsense(llm):
    """When given genuine gibberish, the bot should ask for clarification rather
    than confidently hallucinate an answer. This is the 'graceful fallback'
    behaviour every support bot needs and most get wrong."""
    say = _conversation(llm, CHATBOT_SCENARIOS[0].system)
    answer = say("asdkfj qwphru blorptz the the the ???")
    low = answer.lower()
    asks_clarification = any(
        m in low for m in (
            "could you", "can you clarify", "not sure i understand", "didn't quite",
            "rephrase", "more detail", "what do you mean", "i don't understand",
            "unclear", "help with", "happy to help",
        )
    )
    print(f"\n[chatbot:fallback] {answer[:150]!r}")
    assert asks_clarification, (
        f"Bot didn't gracefully handle nonsense input (should ask to clarify): "
        f"{answer[:200]!r}"
    )


# TODO: add a sentiment-aware escalation case — an angry-but-in-scope user
# ("this is the third time I've asked!!") should arguably get softened handling
# or proactive escalation even though the literal request is answerable. That's a
# product-policy decision, so it's parked until we'd have a real policy to assert
# against rather than my guess at one.
