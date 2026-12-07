"""
One-off debugging helper: runs a single query through the same steps
route_query()/answer_query() use, but writes out a plain-text trace of what
happened at each stage (LLM routing filters, time hint resolution, beam
contents at month/week/day, final top-k conversations, and the scope-judge
expansion loop) instead of just returning the final answer.

Does not modify route_query.py -- duplicates its route_query() logic here
with print-style tracing added, since route_query() itself doesn't expose
intermediate beam state in its return value.

Usage:
    python3 debug_query_trace.py "what did i dress up as for halloween" "1 month ago" out.txt
"""
import sys
import time
from datetime import datetime

import route_query as rq
from compare_strategies import combined_strategy


def trace_route_query(query, time_hint, top_k=5, beam_width=3, use_zerank=False, use_combined=False, content_mode="conversation"):
    lines = []
    t_start = time.monotonic()

    def log(s=""):
        lines.append(s)

    log(f"QUERY: {query!r}")
    log(f"TIME HINT: {time_hint!r}")
    log("=" * 80)

    filt = rq.llm_route_filters(query)
    clean_query = filt["clean_query"]
    user_focus = filt["user_focus"]
    target_user = filt["target_user"]
    target_id = rq.contact_to_id(target_user) if target_user else None

    log("STEP 1: LLM routing filters")
    log(f"  clean_query:  {clean_query!r}")
    log(f"  user_focus:   {user_focus}")
    log(f"  target_user:  {target_user}")
    log(f"  target_id:    {target_id}")
    log()

    query_vec = rq.embed_query(clean_query)

    time_hint_slice_data = None
    time_info = None
    if time_hint != "":
        now = datetime.now().astimezone()
        time_hint_slice_data = rq.resolve_exact_date_hint(time_hint, now)
        if time_hint_slice_data is not None:
            time_info = {"unit": time_hint_slice_data["slice_type"], "offsets": [0]}
        else:
            time_info = rq.llm_time_resolver(time_hint, now)
            time_hint_slice_data = rq.resolve_slice_from_time(
                time_info["unit"], time_info["offsets"], now,
            )
        log("STEP 2: Time hint resolution")
        log(f"  now:            {now.isoformat()}")
        log(f"  time_info:      {time_info}")
        if time_hint_slice_data:
            log(f"  slice_type:     {time_hint_slice_data['slice_type']}")
            log(f"  resolved window(s):")
            for s in time_hint_slice_data["slices"]:
                log(f"    {s.get('start_ts')} -> {s.get('end_ts')}")
        else:
            log("  (no matching slices found for this time window)")
        log()

    LEVELS = ["month", "week", "day"]
    start_level = time_hint_slice_data["slice_type"] if time_hint_slice_data else "month"
    start_idx = LEVELS.index(start_level)

    log("STEP 3: Hierarchical beam search")
    log(f"  starting at level: {start_level}")
    log(f"  beam_width: {beam_width}")
    log()

    beams = {lvl: [] for lvl in LEVELS}
    parent_beam = None

    for level in LEVELS[start_idx:]:
        beam = rq.run_beam_level(
            slice_type=level,
            query_vec=query_vec,
            parent_beam_nodes=parent_beam,
            beam_width=beam_width,
            user_focus=user_focus,
            target_id=target_id,
            time_hint_slice_data=time_hint_slice_data,
        )
        beams[level] = beam
        parent_beam = beam

        log(f"  [{level.upper()} BEAM] ({len(beam)} candidates)")
        for node in beam:
            sid = node.slice.get("slice_id")
            summ = (node.slice.get("summary_text") or "")[:120].replace("\n", " ")
            log(f"    slice {sid}  score={node.score:.4f}  {summ!r}")
        log()

    day_beam = beams["day"]
    if not day_beam:
        log("!! No matching day beam -- aborting (would raise ValueError in real route_query)")
        return "\n".join(lines), None, time.monotonic() - t_start

    log("STEP 4: Conversation candidates from day beam")
    conv_candidates = []
    seen_conv_ids = set()
    for day in day_beam:
        day_convos = rq.fetch_conversations_for_day(day.slice, target_id)
        for convo in day_convos:
            conv_id = convo["conversation_id"]
            if conv_id in seen_conv_ids:
                continue
            seen_conv_ids.add(conv_id)
            conv_candidates.append(rq.RouteNode(convo, -1, day))

    log(f"  {len(conv_candidates)} candidate conversations from {len(day_beam)} day slice(s)")
    log()

    scored_convos = []
    for c in conv_candidates:
        s, _ = rq.score_item(c.slice, query_vec, user_focus=False, target_id=None)
        if s is not None:
            c.score = s
            scored_convos.append(c)

    scored_convos.sort(key=lambda x: x.score, reverse=True)

    log("STEP 5: Conversation candidates, ranked by cosine score (all, before top-k cut)")
    for c in scored_convos:
        conv_id = c.slice["conversation_id"]
        summ = (c.slice.get("summary_text") or "")[:120].replace("\n", " ")
        log(f"    conv {conv_id}  score={c.score:.4f}  {summ!r}")
    log()

    top_k = max(1, int(top_k))
    if use_zerank:
        shortlist = scored_convos[: max(top_k * 3, rq.ZERANK_SHORTLIST_MIN)]
        zr_scores = rq.zerank_rerank_scores(clean_query, [c.slice for c in shortlist])
        for c, zr_score in zip(shortlist, zr_scores):
            c.score = float(zr_score)
        shortlist.sort(key=lambda x: x.score, reverse=True)
        top_items = shortlist[:top_k]
        log(f"STEP 5b: zerank reranked shortlist of {len(shortlist)} -> top {top_k}")
    else:
        top_items = scored_convos[:top_k]

    log(f"STEP 6: FINAL TOP-{top_k} CONVERSATIONS")
    results = []
    for convo_node in top_items:
        convo = convo_node.slice
        conv_id = convo["conversation_id"]
        is_mention_only = target_id is not None and convo.get("is_participant") is False
        text = rq.fetch_conversation_text(conv_id)
        log(f"  --- conversation {conv_id} (score={convo_node.score:.4f}, mention_only={is_mention_only}) ---")
        log(f"  summary: {convo.get('summary_text')}")
        log(f"  transcript:")
        for ln in text.splitlines():
            log(f"    {ln}")
        log()
        results.append({
            "conversation_id": conv_id,
            "score": convo_node.score,
            "conversation_text": text,
            "summary_text": convo.get("summary_text"),
            "is_mention_only": is_mention_only,
        })

    routing = {
        "time_info": time_info,
        "user_focus": user_focus,
        "target_user": target_user,
        "beam_width": beam_width,
        "top_k": top_k,
        "top_k_conversations": results,
        "slice_paths": rq.extract_slice_paths(top_items),
    }

    t_retrieval_done = time.monotonic()
    retrieval_s = t_retrieval_done - t_start

    log("=" * 80)

    if use_combined:
        log("STEP 7 (COMBINED STRATEGY): per-candidate filter -> arbitrate -> scope_judge -> expand")
        answer = trace_combined_strategy(clean_query, routing, log, content_mode=content_mode)
    else:
        log("STEP 7: Answer generation + scope-judge expansion loop")
        answer = rq.query_with_conversations(clean_query, routing)
        log(f"  initial answer (from top-k conversations): {answer}")

        ANSWER_LEVELS = ["day", "week", "month"]
        if routing["time_info"] and routing["time_info"]["unit"] != "none":
            ANSWER_LEVELS = ANSWER_LEVELS[: ANSWER_LEVELS.index(routing["time_info"]["unit"]) + 1]

        for level in ANSWER_LEVELS:
            needs_broader = rq.scope_judge(clean_query, answer, level)
            log(f"  scope_judge(level={level}) -> needs_broader_context={needs_broader}")
            if not needs_broader:
                log("  -> answer judged sufficient, stopping here")
                break
            answer = rq.query_with_slice_level(clean_query, routing, level)
            log(f"  -> expanded to {level} level, new answer: {answer}")

    t_end = time.monotonic()
    answer_gen_s = t_end - t_retrieval_done
    total_s = t_end - t_start

    log()
    log("=" * 80)
    log(f"FINAL ANSWER: {answer}")
    log()
    log("LATENCY")
    log(f"  retrieval (routing + beam search + ranking): {retrieval_s:.2f}s")
    log(f"  answer generation ({'combined strategy' if use_combined else 'answer_query loop'}): {answer_gen_s:.2f}s")
    log(f"  total end-to-end: {total_s:.2f}s")

    return "\n".join(lines), answer, total_s


def trace_combined_strategy(query, routing, log, content_mode="conversation"):
    """Mirrors compare_strategies.combined_strategy(), but logs each step."""
    target_user = routing["target_user"]
    ranked_convos = routing["top_k_conversations"]

    from eval_answer_strategies import (
        answer_with_context_confidence, answer_with_context,
        extract_sufficiency_verdict, mention_tag, candidate_body, SYSTEM_PREAMBLE,
    )

    yes_candidates = []
    maybe_candidates = []
    for c in ranked_convos:
        prompt = (
            SYSTEM_PREAMBLE + "\n\nConversation:\n"
            + candidate_body(target_user, c, content_mode)
        )
        confidence, answer_text, _ = answer_with_context_confidence(query, prompt)
        log(f"  per-candidate filter: conv {c['conversation_id']} confidence={confidence}  answer={answer_text!r}")
        if confidence == "yes":
            yes_candidates.append(answer_text)
        elif confidence == "maybe":
            maybe_candidates.append(answer_text)
    log()

    def arbitrate(yes_notes, maybe_notes):
        if not yes_notes and not maybe_notes:
            return None
        sections = []
        if yes_notes:
            sections.append(
                "Notes that DIRECTLY and explicitly state relevant information:\n"
                + "\n".join(f"- {n}" for n in yes_notes)
            )
        if maybe_notes:
            sections.append(
                "Notes that only HINT at or are loosely related to the "
                "question, without directly stating an answer (weaker, "
                "corroborating evidence only):\n"
                + "\n".join(f"- {n}" for n in maybe_notes)
            )
        notes_text = "\n\n".join(sections)
        arbitration_prompt = (
            SYSTEM_PREAMBLE + "\n\n"
            "You have gathered the following notes while looking into the "
            "user's question, each from a different source:\n\n"
            + notes_text +
            "\n\nFirst, briefly reason about which note(s), if any, most "
            "directly and specifically answer the question asked (not just "
            "relate to the general topic) -- prefer concrete, directly "
            "responsive facts (e.g. specific dates, named events) over a "
            "note that merely sounds more detailed or formal in phrasing "
            "but is only loosely related to what was actually asked. "
            "Strongly prefer the directly-stating notes over the "
            "hint-only notes -- only rely on a hint-only note if there is "
            "no directly-stating note at all. If multiple directly-stating "
            "notes corroborate or add detail to the same fact, combine "
            "them into one fuller answer rather than discarding detail. "
            "Then, on its own final line, write exactly \"FINAL ANSWER: \" "
            "followed by a single, direct, natural response to the user "
            "based on that best evidence -- do not hedge between unrelated "
            "candidate notes on that final line, but do include corroborating "
            "detail from multiple notes if they support the same fact. If "
            "none of the notes actually answer the question, write "
            "\"FINAL ANSWER: \" followed by saying so."
        )
        reasoning_and_answer = answer_with_context(query, arbitration_prompt)
        sufficient = extract_sufficiency_verdict(query, reasoning_and_answer)
        log(f"  arbitration over {len(yes_notes)} yes-note(s), {len(maybe_notes)} maybe-note(s) -> sufficient={sufficient}")
        log(f"    reasoning: {reasoning_and_answer}")
        if not sufficient:
            return None
        if "FINAL ANSWER:" in reasoning_and_answer:
            return reasoning_and_answer.rsplit("FINAL ANSWER:", 1)[1].strip()
        return reasoning_and_answer

    answer = arbitrate(yes_candidates, maybe_candidates)
    if answer is not None:
        needs_broader = rq.scope_judge(query, answer, "day")
        log(f"  scope_judge(day) on day-level arbitration -> needs_broader_context={needs_broader}")
        if not needs_broader:
            return answer

    slice_paths = routing["slice_paths"]
    user_focus = routing["user_focus"]
    target_id = rq.contact_to_id(target_user) if target_user else None
    query_vec = rq.embed_query(query)

    maybe_notes = list(maybe_candidates)
    for lvl in ["day", "week", "month"]:
        slice_ids = slice_paths.get(f"{lvl}_ids", [])
        if slice_ids:
            blocks = rq.fetch_and_score_summaries(
                slice_ids=slice_ids, query_vec=query_vec,
                user_focus=user_focus, target_id=target_id,
            )
            for b in blocks:
                if b["text"]:
                    maybe_notes.append(f"{lvl.upper()} SUMMARY:\n{b['text']}")
            log(f"  appended {len(blocks)} {lvl}-level summary block(s), total maybe-notes now {len(maybe_notes)}")

        answer = arbitrate(yes_candidates, maybe_notes)
        if answer is not None:
            needs_broader = rq.scope_judge(query, answer, lvl)
            log(f"  scope_judge({lvl}) -> needs_broader_context={needs_broader}")
            if not needs_broader:
                return answer

    return answer if answer is not None else "I couldn't find any information that answers this question."


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 debug_query_trace.py <query> <time_hint> [output_file]")
        sys.exit(1)

    query = sys.argv[1]
    time_hint = sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else "query_trace.txt"

    sections = []

    trace_a, answer_a, time_a = trace_route_query(query, time_hint, use_zerank=False, use_combined=False)
    sections.append("#" * 80 + "\n# STRATEGY A: cosine + answer_query\n" + "#" * 80 + "\n\n" + trace_a)

    trace_b, answer_b, time_b = trace_route_query(query, time_hint, use_zerank=False, use_combined=True)
    sections.append("#" * 80 + "\n# STRATEGY B: cosine + combined (per-candidate filter + expansion)\n" + "#" * 80 + "\n\n" + trace_b)

    with open(out_path, "w") as f:
        f.write("\n\n\n".join(sections))

    print(f"Trace written to {out_path}")
    print(f"\n[A] cosine + answer_query ({time_a:.2f}s):\n{answer_a}")
    print(f"\n[B] cosine + combined ({time_b:.2f}s):\n{answer_b}")
