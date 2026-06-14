"""Shared pytest fixtures and skip logic.

The big idea here: a test that needs a live model should *skip*, not *fail*,
when no credentials are configured. A clone-and-run experience for a recruiter
who hasn't got API keys should show a sea of green skips, not red errors — and
CI should still fail loudly when a key IS present and the model misbehaves.
"""

from __future__ import annotations

import os
import sys

import pytest

# Make `utils` importable without installing the package. A setup.py/pyproject
# would be cleaner, but this keeps `git clone && pytest` working with zero steps.
sys.path.insert(0, os.path.dirname(__file__))

from utils.llm_client import get_client, ProviderNotConfigured  # noqa: E402


@pytest.fixture(scope="session")
def llm():
    """The default client, chosen by DEFAULT_PROVIDER. Skips if unconfigured.

    Session-scoped on purpose: model clients are cheap to hold open and we make a
    LOT of calls (the consistency suite alone is N-per-prompt). Re-instantiating
    per test would just re-read env and re-import the SDK for no benefit.
    """
    try:
        return get_client()
    except ProviderNotConfigured as e:
        pytest.skip(f"default provider not configured: {e}")


@pytest.fixture(scope="session")
def anthropic_client():
    try:
        return get_client("anthropic")
    except ProviderNotConfigured as e:
        pytest.skip(f"anthropic not configured: {e}")


@pytest.fixture(scope="session")
def openai_client():
    try:
        return get_client("openai")
    except ProviderNotConfigured as e:
        pytest.skip(f"openai not configured: {e}")


def _any_provider_configured() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("OLLAMA_MODEL"))


def pytest_collection_modifyitems(config, items):
    """If literally nothing is configured, mark every `live` test as skipped up
    front with a clear reason, instead of letting each fixture skip individually
    (which produces noisier output)."""
    if _any_provider_configured():
        return
    skip_live = pytest.mark.skip(reason="no LLM provider configured (set an API key in .env)")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


def pytest_report_header(config):
    provider = os.getenv("DEFAULT_PROVIDER", "anthropic")
    configured = []
    if os.getenv("ANTHROPIC_API_KEY"):
        configured.append("anthropic")
    if os.getenv("OPENAI_API_KEY"):
        configured.append("openai")
    if os.getenv("OLLAMA_MODEL"):
        configured.append("ollama")
    return f"LLM suite | default provider: {provider} | configured: {configured or 'NONE (live tests will skip)'}"
