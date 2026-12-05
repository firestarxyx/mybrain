"""
Shared LLM client configuration for generation calls (summarization, query
routing, answer synthesis). Embeddings are NOT covered here -- see
embedding_backend.py (embeddinggemma via Ollama, 768-dim).

Toggle backend via the LLM_BACKEND env var: "openai" (default) or "ollama".
Both backends are used through the same OpenAI SDK client interface --
Ollama exposes an OpenAI-compatible /v1 endpoint that accepts the same
.responses.create(...) calls this codebase already uses, so no call sites
need to change their logic, only which client/model they construct.
"""

import os
from openai import OpenAI

BACKEND = os.environ.get("LLM_BACKEND", "ollama").lower()

if BACKEND == "ollama":
    GENERATION_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
    _client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
elif BACKEND == "openai":
    GENERATION_MODEL = os.environ.get("OPENAI_GENERATION_MODEL", "gpt-4.1-mini")
    _client = OpenAI()
else:
    raise ValueError(f"Unknown LLM_BACKEND: {BACKEND!r} (expected 'openai' or 'ollama')")


def get_client() -> OpenAI:
    return _client


def get_model() -> str:
    return GENERATION_MODEL


def generate(input, max_output_tokens: int, model: str = None, temperature: float = None):
    """Thin wrapper around .responses.create(...), returning the raw response
    object so call sites keep using resp.output_text exactly as before --
    only the client/model selection changes by backend, not the call shape."""
    kwargs = dict(
        model=model or GENERATION_MODEL,
        input=input,
        max_output_tokens=max_output_tokens,
    )
    if temperature is not None:
        kwargs["temperature"] = temperature
    return _client.responses.create(**kwargs)
