"""
Shared helpers for extracting a prose summary + mentioned-contacts list from
a single LLM call, used by both update_conversations.py (per-conversation)
and update_slices.py (per-slice, from the global summary call).

Mentions are meant to capture third parties referenced in text who are NOT
already participants in the conversation/slice being summarized -- e.g.
someone else's chat telling you "Sarah's moving next month" should make
Sarah findable even though she never sent a message there.

Ollama (the default LLM_BACKEND) has shown two concrete failure modes for
this kind of structured output, verified in eval_mentions_extraction.py:
  1. Wrapping valid JSON in conversational prefix text ("Here is the
     summary..."), despite explicit instructions not to -- recovered here
     by slicing from the first '{' to the last '}'.
  2. Occasionally under-extracting a real mention (false negative), never
     fabricating one that wasn't there (no false positives observed).
Both are treated as acceptable: a missed mention just means that reference
doesn't get surfaced via the mentions path, which is the same kind of lossy
behavior already accepted elsewhere in the summarization hierarchy.
"""

import json
from typing import List, Optional, Tuple

from handle_to_contact import contact_to_id


def parse_summary_and_mentions(raw: str) -> Tuple[Optional[str], List[str]]:
    """
    Parses `{"summary": "...", "mentions": [...]}` from raw LLM output,
    tolerating a conversational prefix/suffix around the JSON object.
    Returns (summary_text_or_None, mention_names) -- on any failure,
    returns (None, []) so callers can fall back to treating `raw` itself
    as the summary with no mentions recorded, rather than crashing.
    """
    data = None
    try:
        data = json.loads(raw)
    except Exception:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(raw[start:end + 1])
            except Exception:
                data = None

    if not isinstance(data, dict):
        return None, []

    summary = data.get("summary")
    if not isinstance(summary, str):
        summary = None

    mentions = data.get("mentions")
    if not isinstance(mentions, list):
        mentions = []
    mentions = [str(m).strip() for m in mentions if str(m).strip()]

    return summary, mentions


def resolve_mention_ids(names: List[str], exclude_ids: Optional[set] = None) -> List[int]:
    """
    Resolves extracted names to canonical handle ids via contact_to_id,
    dropping unresolvable names and anyone in exclude_ids (typically the
    conversation/slice's own participants, so mentions don't just
    duplicate participant info already captured elsewhere).
    """
    exclude_ids = exclude_ids or set()
    resolved = set()
    for name in names:
        uid = contact_to_id(name)
        if uid is not None and uid not in exclude_ids:
            resolved.add(uid)
    return sorted(resolved)
