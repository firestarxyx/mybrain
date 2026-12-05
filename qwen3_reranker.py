"""
Qwen3-Reranker loader/scorer.

Unlike cross-encoder/ms-marco-* and BAAI/bge-reranker-v2-m3 (which are
sequence-classification models with a single relevance-score output head,
directly usable via sentence_transformers.CrossEncoder), Qwen3-Reranker is
a causal LM repurposed for reranking: you format a (query, document) pair
into an instruct-style prompt asking "does this document meet the
requirements of this query? Answer yes or no", run one forward pass, and
read off the relative logit of the "yes" token vs "no" token at the final
position. This follows the exact convention from the model card at
https://huggingface.co/Qwen/Qwen3-Reranker-0.6B.

Scores are returned as the softmax probability of "yes" (higher = more
relevant), matching the direction/scale convention used elsewhere in
eval_cross_encoder.py.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query "
    "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
    "<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"

# Few-shot variant: targets the specific echo_distractor failure mode
# (a reaction/question that repeats the query's topic without answering it)
# by showing one worked example in the FULL task shape -- one query against
# all 5 candidate categories at once, each explicitly labeled -- rather than
# isolated yes/no pairs. This mirrors the actual retrieval task (one query,
# several candidates competing) instead of asking the model to judge pairs
# in isolation. Uses a held-out example, not one of the 24 benchmark items,
# to avoid contaminating the eval.
FEWSHOT_SYSTEM = (
    "You judge whether a summary from someone's text messages ANSWERS their "
    "question. Answer only \"yes\" or \"no\" for the final document. A summary "
    "that repeats, reacts to, or asks the same question is \"no\" -- it must "
    "be \"no\" even if it shares the same person and topic as the query, "
    "unless it actually supplies the answer."
)
FEWSHOT_EXAMPLE_BLOCK = (
    "Here is one worked example showing all 5 kinds of candidate documents "
    "that can appear for a single query, and how each should be judged:\n\n"
    "Query: is sarah moving to a new apartment\n\n"
    "Document (ideal -- directly answers it): \"Sarah said she signed the "
    "lease on a new place downtown and is moving in next month.\"\n"
    "Relevant: yes\n\n"
    "Document (near_miss -- same topic, doesn't answer it): \"Sarah "
    "mentioned she's been looking at apartment listings for a while now.\"\n"
    "Relevant: no\n\n"
    "Document (echo_distractor -- reacts to/repeats the question instead of "
    "answering it): \"Mike texted 'wait, sarah's actually moving?? since "
    "when' when he heard.\"\n"
    "Relevant: no\n\n"
    "Document (distractor -- unrelated, shares a word or two): \"Sarah "
    "complained about her apartment's noisy upstairs neighbors again.\"\n"
    "Relevant: no\n\n"
    "Document (distractor -- unrelated): \"Jordan asked if anyone wanted to "
    "help him move a couch this weekend.\"\n"
    "Relevant: no\n\n"
    "Now judge the real query and document below using the same standard.\n\n"
)


class Qwen3Reranker:
    def __init__(self, model_name="Qwen/Qwen3-Reranker-0.6B", device="cpu", few_shot=False):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
        self.model.eval()
        self.device = device
        self.few_shot = few_shot
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")

    def _format(self, query: str, document: str, instruction: str) -> str:
        if self.few_shot:
            return (
                f"<|im_start|>system\n{FEWSHOT_SYSTEM}<|im_end|>\n"
                f"<|im_start|>user\n{FEWSHOT_EXAMPLE_BLOCK}"
                f"Query: {query}\nDocument: \"{document}\"\nRelevant:"
                f"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        return f"{PREFIX}<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}{SUFFIX}"

    def predict(self, pairs, instruction: str = DEFAULT_INSTRUCTION, batch_size: int = 8):
        scores = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            texts = [self._format(q, d, instruction) for q, d in batch]
            inputs = self.tokenizer(
                texts, padding=True, truncation=True, max_length=2048, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits[:, -1, :]
                true_logits = logits[:, self.token_true_id]
                false_logits = logits[:, self.token_false_id]
                stacked = torch.stack([false_logits, true_logits], dim=1)
                probs = torch.nn.functional.softmax(stacked, dim=1)
                scores.extend(probs[:, 1].tolist())
        return scores
