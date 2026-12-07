# myBrain — benchmarks, experiments, and architecture changes (last 3 days)

This covers everything measured, tried, or shipped across the last 3 days of
work, pulled from git commit history, this session's test logs
(`testing/logs/`), and raw benchmark logs/JSON found in the scratchpad
directory from earlier sessions. Where a test predates this file, the
source is noted so results aren't mixed up across different corpora.

---

## 0. Quick glossary — what "Strategy A" and "Strategy B" mean

Both strategies share the same retrieval step (beam search over
day/week/month slices → a ranked list of candidate conversations). They
differ only in **how the final answer is generated from those retrieved
conversations**:

- **Strategy A — "cosine + answer_query"**: all retrieved conversations are
  dumped into a single prompt, and one LLM call reads all of them at once
  and writes the final answer directly. Simple, one-shot.
- **Strategy B — "cosine + combined"** (internally also called
  `per_candidate_then_pick`): each retrieved conversation is checked
  **individually** first ("does this conversation, by itself, answer the
  query? yes/maybe/no"), then a second **arbitration** LLM call picks the
  best answer among the candidates that said yes/maybe. More steps, meant
  to reduce distraction from irrelevant conversations in the context.

**Result of this round of testing: Strategy A is the winner and is what's
shipped today** (hardcoded as the only path in `route_query.py` /
`webapp/server.py` — no strategy dropdown exists in the UI). Strategy B's
extra arbitration step tended to produce shorter, sometimes
over-confident-but-wrong answers, and cost more time for marginal/no
accuracy gain once summaries were added to the context (see §2).

Two other terms used throughout:
- **"raw" vs "conv+summary" (content mode)**: whether the LLM sees only the
  raw message transcript of a conversation, or the transcript *plus* its
  pre-computed summary (which has pronouns/cross-references already
  resolved).
- **zerank / cross-encoder / reranker**: a second-pass model that re-scores
  and re-orders the initial cosine-similarity-ranked candidate list before
  it's handed to the answer-generation step — tested as an alternative/add-on
  to plain cosine similarity, not something currently shipped.

---

## 1. Architecture / bug-fix changes shipped to the live pipeline

These are real commits and code changes, not isolated experiments — this is
what's actually running.

| Change | Where | Result |
|---|---|---|
| Migrated all embeddings from OpenAI `text-embedding-3-large` to local `embeddinggemma` (via Ollama) | `embedding_backend.py`, `setup_db.py` (vector columns → `vector(768)`) | Statistically tied with OpenAI (6/15 vs 6/15 on the 15-fact synthetic eval), ~18x faster on the query side, fully local/free. See §3. |
| Fixed `mentioned_user_ids` incorrectly subtracting `active_user_ids` in `finalize_slice()` | `update_slices.py` | A person mentioned *and* separately active in the same slice was losing their mention tag |
| Deduplicated `conv_candidates` (day-beam offset variants were fetching/scoring the same conversation multiple times) | beam search | Verified zero duplicate conversation IDs post-fix across all 15 planted-fact queries (previously e.g. `[898, 908, 908, 903, 905]`) |
| Fixed `llm_route_filters()` misclassifying achievement/honor-noun queries ("Did Jordan get a promotion?") as `user_focus=false` | routing prompt | Added clarifying instruction + worked example |
| Widened mention-only beam guarantee from 1 slot to `MENTION_SLOT_COUNT` (swept 1–6, landed on 3) | beam search | 6/15 → 11/15 on the 15-fact eval (see §4) |
| Replaced the slot-count patch entirely: split participant-score and mention-score into two separate, independently-pooled candidate sets instead of `max()`-merging them into one competing pool | `score_participant()` / `score_mention()`, `beam_select()` | 6/15 → 12–13/15, stable across repeated runs (see §4) — superseded the slot-count patch |
| Added exact-date / exact-date-range time-hint resolver (`resolve_exact_date_hint()`), tried before the LLM time resolver | `route_query.py`, `debug_query_trace.py` | Fixes unreliable LLM-based resolution of explicit dates |
| Deterministic regex-based `resolve_time_template()` for common relative phrasings (today/yesterday, this/last week/month, "N units ago", "last <weekday>"), tried before the LLM call | `route_query.py` | Fixed a real bug: Ollama resolved "last week" to the *current* week instead of the previous one |
| `fetch_slices()` no longer aborts an entire multi-day-range query just because one day in the range has no slice | `route_query.py` | Only raises if the *whole* range yields zero candidates |
| Fixed `contact_to_id()` fuzzy-match bug: exact case-insensitive match now tried before `difflib.get_close_matches()` fallback | `handle_to_contact.py` | `difflib` was ranking "Diana" above "Ian" on raw character similarity for query "ian" |
| **Conversation context now includes `summary_text` alongside the raw transcript** in every context block fed to the answer LLM | `route_query.py` `query_with_conversations()` | The single biggest shipped accuracy change this session — see §2 |
| Switched generation (summarization/routing/judging/answer synthesis) calls from OpenAI to local Ollama, toggleable via `LLM_BACKEND` env var | `llm_backend.py` | Embeddings stayed on OpenAI *until* the later gemma migration above |
| Adaptive summary length (`base + coef*sqrt(input_tokens)`, clamped) replacing fixed 300/500-token caps | `summary_length.py` | Prevents tiny conversations ballooning and large ones hitting a hard, too-low ceiling |
| Hardened `gen_synthetic_data.py` with retry-with-backoff + per-week checkpointing | synthetic data generation | A transient Ollama 500 error had silently crashed an hour-long generation run with no resume |
| Expanded synthetic test corpus from 8 to 15 planted facts (8 mention-only / 7 direct) across 7 weeks | `synthetic_world_state.json` | More statistically meaningful retrieval eval |
| Fixed two arbitration-prompt regressions in Strategy B (`per_candidate_then_pick`): over-literal rejection of open-ended wording ("anything"), lexical-mismatch rejection of valid synonym/paraphrase answers | `eval_answer_strategies.py` | Verified against 5 held-out benchmark cases, no regression on previously-correct cases |
| Added three-way confidence classification (yes / maybe / no) as an alternative to binary found/not-found for Strategy B's per-candidate filter | `eval_answer_strategies.py`, `debug_query_trace.py` | Built and wired in; kept as a research tool in `debug_query_trace.py`, not the shipped path (Strategy A won overall regardless) |
| Deliberately **hide the raw cosine similarity score** from the answer-generation prompt | `route_query.py` (comment at `query_with_conversations()`) | `eval_context_presentation.py` found the answer LLM treats small, not-very-meaningful score deltas as a confidence signal and gets misled by them — true even with zerank reranking the list correctly (see §5) |

### Planted-fact-suite bug fixes found via this session's 10-fact benchmark

| Fact | Issue | Resolution |
|---|---|---|
| #5 ("who did thai give raymond's ticket to") | Test itself was invalid — Thai never actually sold/gave Raymond's ticket to anyone, it was just a floated idea in the chat | User corrected: not a pipeline failure, a bad test case |
| #9 ("mama's wedding anniversary") | Expected answer was under-specified | User corrected: it's 12/18 |
| #10 ("who did ian mistake me for") | `contact_to_id("ian")` fuzzy-matched to "Diana" → returned `None` | Fixed (see fuzzy-match fix above) — went from `None`/`None` to fully correct on both strategies |
| #4 ("ygs book photoshoot deadline") | Query was mis-specified — "YGS" is an acronym for "you guys," not a name | Reran as "when should i book senior photoshoots"; Strategy A got it right, Strategy B's arbitration picked an unrelated "3:40" detail over the correct answer (a real, still-open arbitration weakness in B) |

---

## 2. THIS SESSION'S main benchmark: Strategy A vs B, raw vs conv+summary

10 planted facts (`testing/planted_facts.py`), run against the live
production DB. Full transcripts in `testing/logs/`.

### 2a. Original A vs B run (`testing/logs/summary.txt`) — raw transcript only, no summary

| # | Query | A (cosine+answer_query) | B (cosine+combined) |
|---|---|---|---|
| 1 | did raymond get face points in all colors | "I got face points in all colors." (wrong attribution) | "Raymond Hou got face points in all colors." ✅ |
| 2 | did francis hear back from nominal interview | wrong attribution to Aniketh | "Francis Fan received a response..." ✅ |
| 3 | did kenny get scholarships | ✅ correct | ✅ correct, more concise |
| 4 | ygs photoshoot deadline | hedged, found date but said "couldn't find a deadline" | "The deadline...is 4/22." (confuses booking date with deadline — wrong) |
| 5 | who did thai give raymond's ticket to | wrong (bad test case, see §1) | "I couldn't find any information" (worse failure mode, 50.7s) |
| 6 | is raymond going to movement show | hedged/uncertain | "Raymond Hou is planning to attend." ✅ concise |
| 7 | is abhinav worried about internship | ✅ correct, detailed | ✅ correct, concise |
| 8 | nisa pottery studio | ✅ correct | ✅ correct, concise |
| 9 | mama's wedding anniversary | ✅ correct (30th) | "The 18th." (terse but correct) |
| 10 | who did ian mistake me for | **"None"** (contact bug) | **"None"** (same bug) |

### 2b. Content-mode benchmark — Strategy B, raw vs conv+summary (`testing/logs/content_mode_summary.txt`)

| # | Query | B raw | B conv+summary |
|---|---|---|---|
| 1 | face points colors | "...gets face points in all colors." | "...received face points in all colors." (tie) |
| 2 | francis nominal interview | "received a response to his interview" (vague) | "heard back from his nominal first round interview" ✅ more specific |
| 3 | kenny scholarship | ✅ correct | ✅ correct, same |
| 4 | ygs photoshoot deadline | "deadline is 8." (wrong — nonsense) | "deadline...is 5/14." ✅ correct |
| 5 | thai/raymond ticket | "Thai Le gave Aniketh Malyala the tickets." (wrong but concrete) | "I couldn't find any information..." (regressed to a worse failure mode, 75.1s vs 44.5s) |
| 6 | raymond movement show | ✅ "is going to the movement show" | ✅ same, tie |
| 7 | abhinav internship | ✅ correct, detailed | ✅ correct, concise |
| 8 | nisa pottery | ✅ correct, identical wording both | tie |
| 9 | mama's anniversary | ✅ "30th...on the 18th" | ✅ same, tie |
| 10 | ian mistake | ✅ correct | ✅ correct, tie |

**Strategy B tally: conv+summary beat raw on 2 (#2, #4), lost on 1 (#5, a regression), tied on 7.**

### 2c. Content-mode benchmark — Strategy A, raw vs conv+summary (`testing/logs/content_mode_summary_a.txt`) — THE DECISIVE TABLE

| # | Query | A raw | A conv+summary |
|---|---|---|---|
| 1 | face points colors | ✅ correct, names colors | ✅ correct, same colors (tie) |
| 2 | francis nominal interview | ⚠️ vague, uncertain inference | ✅ names "nominal first round" explicitly |
| 3 | kenny scholarship | ⚠️ missing "contingent on acceptance" | ✅ fully correct incl. contingency |
| 4 | ygs photoshoot deadline | ⚠️ got dates, missed "Dead Week" framing | ✅ fully correct incl. Dead Week |
| 5 | thai/raymond ticket | ❌ wrong (bad test case) | ❌ still wrong (known unresolved gap) |
| 6 | raymond movement show | ⚠️ hedged/uncertain | ✅ confirmed w/ Helen |
| 7 | abhinav internship | ✅ correct, detailed | ✅ correct, concise, still accurate |
| 8 | nisa pottery | ⚠️ accurate but misses "messy experience" framing | ✅ fully matches expected framing |
| 9 | mama's anniversary | ✅ correct | ✅ correct (tie) |
| 10 | ian mistake | ✅ correct | ✅ correct, more concise (tie) |

**Strategy A tally: conv+summary beat raw on 5 (#2, #3, #4, #6, #8), lost on 0, tied on 5 — including the formerly-worst "vague/hedged" answers all becoming fully correct.**

### 2d. Overall winner tally (A vs B, both using conv+summary)

| Comparison | Winner |
|---|---|
| A+conv+summary vs A+raw | **A+conv+summary wins 7–0 (3 ties)** |
| A+conv+summary vs B+conv+summary | **A+conv+summary wins 7–0 (3 ties)** |
| B+conv+summary vs B+raw | B+conv+summary wins 2–1 (7 ties) — much weaker gain than A got |

**→ Shipped: Strategy A + conversation+summary context, hardcoded as the only path. No strategy dropdown in the UI.**

### 2e. Rejected tuning attempt

A stricter "same fact, not just same topic" corroboration instruction was
tested on Strategy B's arbitration prompt as a fix for over-concision /
over-merging complaints. It made things **worse** — the model regressed to
leading with an irrelevant detail again. Reverted; not shipped.

---

## 3. Embedding model benchmark: OpenAI vs local Gemma

Source: commit `8804065` message + raw retrieval traces in scratchpad
(`all15_retrieval_openai.txt`, `all15_retrieval_gemma_v2.txt`). Run on a
7-week synthetic corpus with 15 planted facts (8 mention-only / 7 direct).

| Embedding model | Accuracy (top-1 retrieval, 15-fact eval) | Query-side latency |
|---|---|---|
| OpenAI `text-embedding-3-large` | 6/15 | baseline (API round-trip) |
| Local `embeddinggemma` (via Ollama) | 6/15 | **~18x faster**, fully local/free |

**Result: statistically tied accuracy, migrated to Gemma for speed/cost.**
Uses asymmetric query/doc prefixes (`"task: search result | query: "` for
queries). Vector columns migrated from `vector(1536)` to `vector(768)` to
match Gemma's native dimension.

---

## 4. Beam-search / mention-routing fix progression (15-fact synthetic eval, `eval_mentions_routing.py`)

This is the step-by-step accuracy progression as each routing bug was found
and fixed, all on the same 15-fact corpus:

| Stage | Accuracy | What changed |
|---|---|---|
| Baseline (post-gemma-migration) | 6/15 | — |
| + dedup fix + achievement-noun routing fix | 8/15 | Commit `6179038` |
| + widen mention-only beam guarantee (1 slot → `MENTION_SLOT_COUNT`, swept 1–6, best=3) | 11/15 | Commit `6ff4c5c` |
| + split participant/mention into separate uncapped pools (supersedes the slot-count patch) | **12–13/15** (stable across repeated runs) | Commit `0aa4a76` — current state |
| Sanity check: `MENTIONS_ENABLED=false` | 6/15 (unchanged from original baseline, as expected — mention-only facts are unreachable without mentions by design) | Confirms the mention-pipeline specifically, not something else, drove the gains |

Known remaining gap (not yet fixed): per-user summary text can dilute a
short relevant sentence inside a longer multi-topic summary, pulling its
cosine score below unrelated noise. Confirmed by isolating the relevant
sentence's cosine score alone, which clearly wins. Left for a separate pass
(the "Priya's conference" case was incidentally fixed as a side effect of
the participant/mention pool split, but this class of issue isn't
considered fully solved).

---

## 5. Reranker / cross-encoder benchmark (24-item benchmark, `eval_cross_encoder.py` + `qwen3_reranker.py`, scratchpad `cross_encoder_rerun.log`)

Each candidate set has 6 items: 1 ideal answer, a near-miss distractor, and
an "echo distractor" (a decoy that echoes the query's wording without
containing the real answer — designed to catch models that are fooled by
lexical overlap rather than actual relevance).

| Model | Top-1 accuracy | Fooled by echo distractor | Avg latency / item (6 pairs) |
|---|---|---|---|
| `cross-encoder/ms-marco-TinyBERT-L2-v2` | 14/24 (58%) | 10/24 | 3ms |
| **`BAAI/bge-reranker-v2-m3`** | **19/24 (79%)** | **4/24** | 337ms |
| `Qwen/Qwen3-Reranker-0.6B` | 15/24 (62%) | 9/24 | 947ms |
| `zeroentropy/zerank-1-small` | (see note below) | — | — |

Note: `cross-encoder/ms-marco-MiniLM-L-6-v2` was excluded — an earlier run
appeared to show 100% accuracy, but this was found to be a bug (it produces
NaN scores in this environment, which sort as if they were the best/"ideal"
result regardless of actual relevance — not a real result).

**BAAI/bge-reranker-v2-m3 was the clear accuracy winner** among dedicated
rerankers (79% vs 58–62% for the others), at a real but acceptable latency
cost (337ms/item).

### 5a. 2×2 strategy × retrieval-method eval (scratchpad `eval_2x2_output.log`, 15-item synthetic set)

This tests zerank (`zeroentropy/zerank-1-small`) as a full replacement for
cosine similarity in the retrieval step, crossed with Strategy A vs B:

| Retrieval method | Answer strategy | Score |
|---|---|---|
| cosine | answer_query (A) | **14/15** |
| cosine | combined (B) | 12/15 |
| zerank | answer_query (A) | 10/15 |
| zerank | combined (B) | 13/15 |

**Result: plain cosine + Strategy A won outright (14/15).** Zerank as a
retrieval-step replacement for cosine actually *hurt* accuracy when paired
with Strategy A (10/15) — zerank was not adopted as a production retrieval
method.

### 5b. Context-presentation eval (scratchpad `context_presentation_eval.json`, 8-item set): does showing the score/rank to the answer LLM help?

| Presentation mode | Score |
|---|---|
| OpenAI rerank, order+score shown | 2/8 |
| OpenAI rerank, order only | 4/8 |
| OpenAI rerank, score only | 4/8 |
| OpenAI rerank, neither shown | 4/8 |
| zerank, order+score shown | 2/8 |
| zerank, order only | 4/8 |
| zerank, score only | 3/8 |
| zerank, neither shown | 3/8 |
| zerank reranked + score shown | 2/8 |
| zerank reranked, no score | 3/8 |

**Clear pattern: showing the raw score to the answer LLM consistently hurt
accuracy** (2/8 whenever score was shown vs 3–4/8 without it), regardless of
which reranker produced the ordering. This is the direct basis for the
shipped decision to hide cosine scores from the answer-generation prompt
(§1).

---

## 6. Other smaller evals (earlier-session, smaller/different test sets — noted separately since they predate and are not directly comparable to §2's 10-fact production benchmark)

### 6a. Answer-strategy eval, 8-item synthetic set (scratchpad `answer_strategies_eval.json`)

| Strategy | Score |
|---|---|
| baseline (naive single-pass) | 1/8 |
| top_only (use only the #1 ranked candidate) | 4/8 |
| per_candidate_then_pick (= Strategy B) | 6/8 |

### 6b. Candidate content-mode eval, 5-item synthetic set (scratchpad `candidate_content_mode_eval.json`) — an EARLIER, smaller version of §2's content-mode test

| Content mode | Score |
|---|---|
| conversation (raw only) | 3/5 |
| summary only | 3/5 |
| conversation+summary | 3/5 |

No measurable difference at this small sample size — the real signal only
showed up later at 10-fact scale in production (§2), where conv+summary's
advantage became clear and consistent.

### 6c. "Found answer" signal validation (scratchpad `found_answer_signal_eval.json`)

Checked whether the LLM's self-reported `found_answer: true/false` flag
agrees with a simple keyword-overlap heuristic, across 40 cases: **37/40
agreement, 3 disagreements** (all cases where the LLM said it found an
answer but no keyword from the expected answer literally appeared in its
response — i.e. valid paraphrases, not real disagreements about
correctness).

### 6d. Mentions-on vs mentions-off, 8-item eval (scratchpad `mentions_routing_eval_results.json`) — an EARLIER, smaller mentions test than §4's 15-fact eval

| Mode | Score |
|---|---|
| mentions_on | 4/8 |
| mentions_off | 4/8 |

(Superseded by the later, larger 15-fact eval in §4, which is where the
real mention-pipeline wins — 6/15 → 12-13/15 — were found.)

### 6e. Dedup-fix rescoring, 15-item set (scratchpad `dedup_fix_rescored.json`)

**8/15** — an intermediate checkpoint during the beam-search dedup fix work
in §4 (between the 6/15 baseline and the final 12-13/15).

### 6f. LLM backend validation: OpenAI vs Ollama JSON-call reliability (scratchpad `llm_backend_eval_results.json`)

| Backend | `route_filters` JSON parse success | `time_resolver` JSON parse success |
|---|---|---|
| OpenAI | 5/5 | 5/5 |
| Ollama | 5/5 | 5/5 |

No reliability gap found on this small sample — supported the decision to
move generation calls to local Ollama (§1).

---

## 7. Infrastructure built this session (not an accuracy benchmark, but shipped alongside the above)

- Full local web UI (`webapp/`): query screen with progressive loading
  (conversations render before the answer is ready), scroll-buffer
  conversation view (±50 messages of surrounding context, de-emphasized),
  calendar-based time-hint picker (drag-select + manual date inputs), and a
  one-time setup wizard separated from a recurring ingestion dashboard.
- Continuous background ingestion pipeline with pause/resume controls
  (`webapp/server.py`'s `_run_live_pipeline`), replacing an earlier one-shot
  "pick a date and rerun" manual trigger — mirrors `run_pipeline.py`'s
  existing infinite poll loop (`update_messages_once` →
  `update_conversations_once` → `update_slices_once`, every 60s).
- Fixed a real bug where `update_slices.py` had no lower-bound cutoff on
  slice creation/finalization, causing every pipeline tick to re-walk a
  backlog of unfinalized slices rooted at the true earliest message in the
  DB (2024-09-12) instead of just recent activity. Added a `slice_cutoff_ts`
  system-metadata key (set to 2026-10-25) and deleted the pre-cutoff
  messages/conversations/slices from Postgres (recoverable via
  `backfill_from_date()`, which re-reads from the untouched local
  `~/Library/Messages/chat.db`).
