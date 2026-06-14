"""Shared test infrastructure for the LLM testing suite.

Kept deliberately thin — the interesting logic lives in llm_client (provider
plumbing) and evaluator (scoring). fixtures holds the datasets so the test files
read like specifications rather than data dumps.
"""
