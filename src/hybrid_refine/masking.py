from __future__ import annotations

from hybrid_refine.config import MaskingConfig
from hybrid_refine.types import DraftResult, MaskPlan, TokenRecord


def select_low_confidence_tokens(
    tokens: list[TokenRecord],
    config: MaskingConfig,
) -> list[int]:
    if not tokens:
        return []

    candidates: set[int] = set()

    if config.confidence_threshold is not None:
        candidates.update(
            idx for idx, token in enumerate(tokens) if token.probability < config.confidence_threshold
        )

    if config.mask_fraction is not None and config.mask_fraction > 0:
        k = max(1, round(len(tokens) * config.mask_fraction))
        ranked = sorted(range(len(tokens)), key=lambda idx: tokens[idx].probability)
        candidates.update(ranked[:k])

    if not candidates and config.min_masks > 0:
        ranked = sorted(range(len(tokens)), key=lambda idx: tokens[idx].probability)
        candidates.update(ranked[: min(config.min_masks, len(tokens))])

    selected = sorted(candidates, key=lambda idx: tokens[idx].probability)

    if config.max_masks is not None:
        selected = selected[: config.max_masks]

    if len(selected) < config.min_masks:
        selected_set = set(selected)
        ranked = sorted(range(len(tokens)), key=lambda idx: tokens[idx].probability)
        for idx in ranked:
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
            if len(selected) >= config.min_masks:
                break

    return sorted(selected)


def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    valid = sorted((start, end) for start, end in spans if end > start)
    if not valid:
        return []

    merged = [valid[0]]
    for start, end in valid[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def build_mask_plan(draft: DraftResult, config: MaskingConfig) -> MaskPlan:
    indices = select_low_confidence_tokens(draft.generated_tokens, config)
    spans = merge_spans(
        [
            (draft.generated_tokens[idx].start_char, draft.generated_tokens[idx].end_char)
            for idx in indices
        ]
    )
    fraction = len(indices) / max(1, len(draft.generated_tokens))
    return MaskPlan(
        token_indices=indices,
        char_spans=spans,
        threshold=config.confidence_threshold,
        mask_fraction=fraction,
    )


def mask_text_by_spans(text: str, spans: list[tuple[int, int]], mask_token: str) -> str:
    if not spans:
        return text

    pieces: list[str] = []
    cursor = 0
    for start, end in merge_spans(spans):
        pieces.append(text[cursor:start])
        pieces.append(mask_token)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)
