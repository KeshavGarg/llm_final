from hybrid_refine.config import MaskingConfig
from hybrid_refine.masking import build_mask_plan, mask_text_by_spans, merge_spans, select_low_confidence_tokens
from hybrid_refine.types import DraftResult, TokenRecord


def records(probs):
    out = []
    cursor = 10
    for idx, prob in enumerate(probs):
        out.append(
            TokenRecord(
                token_id=idx,
                text=f"t{idx}",
                probability=prob,
                start_char=cursor,
                end_char=cursor + 2,
            )
        )
        cursor += 2
    return out


def test_select_threshold_and_fraction():
    selected = select_low_confidence_tokens(
        records([0.9, 0.02, 0.3, 0.01]),
        MaskingConfig(confidence_threshold=0.05, mask_fraction=None, min_masks=0),
    )
    assert selected == [1, 3]

    selected = select_low_confidence_tokens(
        records([0.9, 0.02, 0.3, 0.01]),
        MaskingConfig(confidence_threshold=None, mask_fraction=0.25, min_masks=0),
    )
    assert selected == [3]


def test_min_masks_selects_lowest_probability():
    selected = select_low_confidence_tokens(
        records([0.9, 0.8, 0.7]),
        MaskingConfig(confidence_threshold=0.01, mask_fraction=None, min_masks=1),
    )
    assert selected == [2]


def test_merge_and_mask_text():
    assert merge_spans([(5, 8), (1, 3), (3, 5), (10, 11)]) == [(1, 8), (10, 11)]
    assert mask_text_by_spans("abcdefghij", [(2, 4), (6, 8)], "<mask>") == "ab<mask>ef<mask>ij"


def test_build_mask_plan_uses_generated_offsets():
    draft = DraftResult(
        prompt="0123456789",
        generated_text="abcdef",
        full_text="0123456789abcdef",
        generated_tokens=records([0.9, 0.01, 0.8]),
        runtime_seconds=0.0,
    )
    plan = build_mask_plan(draft, MaskingConfig(confidence_threshold=0.05, min_masks=0))
    assert plan.token_indices == [1]
    assert plan.char_spans == [(12, 14)]
