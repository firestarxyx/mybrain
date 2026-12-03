"""
Adaptive summary length targeting.

Target length scales sub-linearly with input size (sqrt-shaped) rather than
being left uncapped or using a single fixed max_output_tokens everywhere.
Bounds are tuned per layer from empirical input/output token distributions
measured against the real corpus (see conversation history / analysis notes):
tiny inputs get a floor that can't exceed their own input size (no padding
a 2-message exchange into a paragraph), large inputs get a hard ceiling
(no runaway growth regardless of how much input there is).
"""

import math
import tiktoken

_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_enc.encode(text))


# (base, coef, floor, ceiling) per layer -- base + coef*sqrt(input_tokens),
# clamped to [min(floor, input_tokens), min(ceiling, input_tokens)]
LAYER_BOUNDS = {
    "conversation":  dict(base=6,  coef=6, floor=8,   ceiling=150),
    "peruser_day":   dict(base=15, coef=8, floor=10,  ceiling=300),
    "peruser_week":  dict(base=20, coef=8, floor=15,  ceiling=350),
    "peruser_month": dict(base=25, coef=8, floor=20,  ceiling=400),
    "slice_day":     dict(base=30, coef=6, floor=50,  ceiling=350),
    "slice_week":    dict(base=40, coef=6, floor=80,  ceiling=450),
    "slice_month":   dict(base=50, coef=6, floor=100, ceiling=600),
}

# max_output_tokens is a generation safety ceiling, not the targeting
# mechanism itself -- give the model headroom above its target so a
# well-behaved response is never truncated mid-sentence.
MAX_OUTPUT_MARGIN = 1.5
MIN_MAX_OUTPUT_TOKENS = 40


def compute_target_tokens(input_tokens: int, layer: str) -> int:
    bounds = LAYER_BOUNDS[layer]
    if input_tokens <= 0:
        return 0
    raw_target = bounds["base"] + bounds["coef"] * math.sqrt(input_tokens)
    floor = min(bounds["floor"], input_tokens)
    ceiling = min(bounds["ceiling"], input_tokens) if input_tokens < bounds["ceiling"] else bounds["ceiling"]
    return max(floor, min(raw_target, ceiling))


def target_and_max_output(input_text: str, layer: str) -> tuple[int, int]:
    """Returns (target_tokens, max_output_tokens) for a given input and layer."""
    input_tokens = count_tokens(input_text)
    target = compute_target_tokens(input_tokens, layer)
    max_output = max(MIN_MAX_OUTPUT_TOKENS, int(target * MAX_OUTPUT_MARGIN))
    return int(round(target)), max_output
