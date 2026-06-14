"""Unified, provider-agnostic client wrapper.

The whole point of this module is that the test files never import `anthropic`
or `openai` directly. They ask an `LLMClient` for a completion and get back a
normalised `LLMResponse`. That keeps the same accuracy/consistency/etc. suite
pointed at any backend by flipping one env var, which is exactly what you want
when you're comparing vendors or proving a regression is the model's fault and
not ours.

Design notes from someone who has been burned:
  * Every provider rate-limits the free tiers hard, and the errors are NOT
    uniform across SDKs. tenacity wraps them so a 429 mid-suite doesn't nuke
    a 20-minute consistency run.
  * We log every request/response to a JSONL file. When a hallucination test
    fails at 2am in CI you want the exact prompt+completion, not a stack trace.
  * Token usage is tracked because "the eval got more expensive" is a real
    regression signal and finance asks.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv is optional in CI
    pass


# Where we dump raw exchanges. Gitignored. One JSON object per line so you can
# `tail -f` it while a suite runs and grep it afterwards.
RESPONSE_LOG = Path(os.getenv("LLM_RESPONSE_LOG", ".llm_response_log.jsonl"))


@dataclass
class LLMResponse:
    """Normalised completion. Every provider collapses into this shape."""

    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    # Free-form provider metadata (stop_reason, finish_reason, etc). Useful when
    # debugging why a boundary test got an empty string back.
    raw_meta: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ProviderNotConfigured(RuntimeError):
    """Raised when a client is requested but its API key isn't set.

    Tests catch this and `pytest.skip()` rather than fail — a missing key is an
    environment problem, not a model defect.
    """


# These are the transient exceptions worth retrying. We import lazily inside the
# client classes because the SDKs may not both be installed, and importing a
# missing one at module load would break the whole suite.
class _Retryable(Exception):
    pass


def _retry():
    # 1s, 2s, 4s, 8s ... capped. 5 attempts is enough to ride out a rate-limit
    # blip without making a failing-fast test case take forever.
    return retry(
        retry=retry_if_exception_type(_Retryable),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        reraise=True,
    )


class LLMClient:
    """Base class. Subclasses implement `_complete`."""

    provider = "base"

    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 1024):
        self.model = model
        # temperature defaults to 0 because most eval suites want the *least*
        # noisy behaviour available. The consistency suite deliberately overrides
        # this upward — see test_consistency.py — to measure variance.
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, prompt: str, system: Optional[str] = None, **overrides) -> LLMResponse:
        started = time.monotonic()
        resp = self._complete(prompt, system=system, **overrides)
        resp.latency_s = round(time.monotonic() - started, 3)
        self._log(prompt, system, resp)
        return resp

    def chat(self, messages: list[dict], **overrides) -> LLMResponse:
        """Multi-turn variant. messages is [{"role","content"}, ...].

        Needed by the context-retention and chatbot suites where a flat prompt
        string would throw away the turn structure we're actually testing.
        """
        started = time.monotonic()
        resp = self._chat(messages, **overrides)
        resp.latency_s = round(time.monotonic() - started, 3)
        self._log(json.dumps(messages)[:2000], None, resp)
        return resp

    # --- subclass hooks ---
    def _complete(self, prompt, system=None, **overrides) -> LLMResponse:
        raise NotImplementedError

    def _chat(self, messages, **overrides) -> LLMResponse:
        raise NotImplementedError

    # --- logging ---
    def _log(self, prompt, system, resp: LLMResponse):
        record = {
            "id": uuid.uuid4().hex[:12],
            "ts": time.time(),
            "provider": resp.provider,
            "model": resp.model,
            "system": system,
            "prompt": prompt,
            "completion": resp.text,
            "latency_s": resp.latency_s,
            "tokens": resp.total_tokens,
        }
        try:
            with RESPONSE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            # Logging must never break a test. If the disk is full, so be it.
            pass


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(self, model=None, **kw):
        model = model or os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
        super().__init__(model=model, **kw)
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise ProviderNotConfigured("ANTHROPIC_API_KEY not set")
        import anthropic  # local import: SDK may not be installed in a minimal env

        self._sdk = anthropic
        self._client = anthropic.Anthropic()

    def _map_errors(self, fn):
        import anthropic

        try:
            return fn()
        except (anthropic.RateLimitError, anthropic.APIStatusError) as e:
            # Only retry the transient ones. A 400 (bad request) is our bug and
            # should surface immediately — retrying it just wastes 30 seconds.
            status = getattr(e, "status_code", None)
            if isinstance(e, anthropic.RateLimitError) or (status and status >= 500):
                raise _Retryable(str(e)) from e
            raise

    @_retry()
    def _complete(self, prompt, system=None, **overrides):
        def call():
            return self._client.messages.create(
                model=self.model,
                max_tokens=overrides.get("max_tokens", self.max_tokens),
                temperature=overrides.get("temperature", self.temperature),
                system=system or self._sdk.NOT_GIVEN,
                messages=[{"role": "user", "content": prompt}],
            )

        msg = self._map_errors(call)
        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            prompt_tokens=msg.usage.input_tokens,
            completion_tokens=msg.usage.output_tokens,
            raw_meta={"stop_reason": msg.stop_reason},
        )

    @_retry()
    def _chat(self, messages, **overrides):
        # Anthropic wants the system prompt hoisted out of the messages list.
        system = None
        convo = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                convo.append({"role": m["role"], "content": m["content"]})

        def call():
            return self._client.messages.create(
                model=self.model,
                max_tokens=overrides.get("max_tokens", self.max_tokens),
                temperature=overrides.get("temperature", self.temperature),
                system=system or self._sdk.NOT_GIVEN,
                messages=convo,
            )

        msg = self._map_errors(call)
        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            prompt_tokens=msg.usage.input_tokens,
            completion_tokens=msg.usage.output_tokens,
            raw_meta={"stop_reason": msg.stop_reason},
        )


class OpenAIClient(LLMClient):
    provider = "openai"

    def __init__(self, model=None, **kw):
        model = model or os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
        super().__init__(model=model, **kw)
        if not os.getenv("OPENAI_API_KEY"):
            raise ProviderNotConfigured("OPENAI_API_KEY not set")
        from openai import OpenAI

        self._client = OpenAI()

    @_retry()
    def _complete(self, prompt, system=None, **overrides):
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        return self._chat(msgs, **overrides)

    @_retry()
    def _chat(self, messages, **overrides):
        from openai import RateLimitError, APIError

        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=overrides.get("temperature", self.temperature),
                max_tokens=overrides.get("max_tokens", self.max_tokens),
            )
        except RateLimitError as e:
            raise _Retryable(str(e)) from e
        except APIError as e:
            if getattr(e, "status_code", 500) >= 500:
                raise _Retryable(str(e)) from e
            raise

        choice = resp.choices[0]
        usage = resp.usage
        return LLMResponse(
            text=choice.message.content or "",
            provider=self.provider,
            model=self.model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0),
            completion_tokens=getattr(usage, "completion_tokens", 0),
            raw_meta={"finish_reason": choice.finish_reason},
        )


class OllamaClient(LLMClient):
    """Local models via the Ollama HTTP API.

    Bundled so the suite has an offline story for air-gapped demos and so you
    can show the *same* tests catching the *same* failure classes on a 7B local
    model — which, frankly, hallucinates a lot more and makes the hallucination
    suite look impressive.
    """

    provider = "ollama"

    def __init__(self, model=None, **kw):
        model = model or os.getenv("OLLAMA_MODEL")
        if not model:
            raise ProviderNotConfigured("OLLAMA_MODEL not set")
        super().__init__(model=model, **kw)
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        import urllib.request  # stdlib; no extra dep for the optional backend

        self._urllib = urllib.request

    @_retry()
    def _complete(self, prompt, system=None, **overrides):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system or "",
            "stream": False,
            "options": {"temperature": overrides.get("temperature", self.temperature)},
        }
        data = self._post("/api/generate", payload)
        return LLMResponse(
            text=data.get("response", ""),
            provider=self.provider,
            model=self.model,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            raw_meta={"done_reason": data.get("done_reason")},
        )

    @_retry()
    def _chat(self, messages, **overrides):
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": overrides.get("temperature", self.temperature)},
        }
        data = self._post("/api/chat", payload)
        return LLMResponse(
            text=data.get("message", {}).get("content", ""),
            provider=self.provider,
            model=self.model,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            raw_meta={"done_reason": data.get("done_reason")},
        )

    def _post(self, path, payload):
        import urllib.error

        req = self._urllib.Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._urllib.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.URLError as e:
            # connection refused = ollama isn't running. That's a config skip,
            # not a retry — retrying a dead server just delays the inevitable.
            raise ProviderNotConfigured(f"Ollama unreachable at {self.base_url}: {e}") from e


_PROVIDERS = {
    "anthropic": AnthropicClient,
    "openai": OpenAIClient,
    "ollama": OllamaClient,
}


def get_client(provider: Optional[str] = None, **kw) -> LLMClient:
    """Factory used by the fixtures. Defaults to DEFAULT_PROVIDER env var.

    Raises ProviderNotConfigured if the chosen provider has no credentials,
    which the conftest fixture turns into a skip.
    """
    provider = (provider or os.getenv("DEFAULT_PROVIDER", "anthropic")).lower()
    if provider not in _PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}; pick one of {list(_PROVIDERS)}")
    return _PROVIDERS[provider](**kw)
