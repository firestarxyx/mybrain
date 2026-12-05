"""
Shared embedding helper. Uses embeddinggemma via Ollama (local, 768-dim,
asymmetric query/doc prefixes) -- replaces the prior OpenAI
text-embedding-3-large setup after eval_embedding_benchmark.py showed
gemma_asymmetric ties OpenAI on top-1 accuracy (19/24, same 4 echo-fooled
cases) while being ~18x faster on the query side and local/free.

All vector columns in the schema are 768-dim to match (see setup_db.py).
"""

import requests

OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
GEMMA_MODEL = "embeddinggemma"

# EmbeddingGemma's documented convention (Google model card): both sides
# get a prefix. Query side names the task; document side uses "title: none"
# when no title is available.
GEMMA_QUERY_PREFIX = "task: search result | query: "
GEMMA_DOC_PREFIX = "title: none | text: "


def _embed(text: str) -> list[float]:
    resp = requests.post(OLLAMA_EMBED_URL, json={"model": GEMMA_MODEL, "input": text}, timeout=60)
    resp.raise_for_status()
    return resp.json()["embeddings"][0]


def embed_query(text: str) -> list[float]:
    """Embed a search query (asymmetric query-side prefix)."""
    return _embed(GEMMA_QUERY_PREFIX + text)


def embed_document(text: str) -> list[float]:
    """Embed a document/summary to be searched against (asymmetric doc-side prefix)."""
    return _embed(GEMMA_DOC_PREFIX + text)
