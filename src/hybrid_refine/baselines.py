from __future__ import annotations

import torch

from hybrid_refine.sampling import choose_from_logits
from hybrid_refine.types import DraftResult, MaskPlan


@torch.no_grad()
def topk_resample_low_confidence_tokens(
    *,
    draft: DraftResult,
    mask_plan: MaskPlan,
    model,
    tokenizer,
    device: torch.device,
    temperature: float = 1.0,
    top_k: int | None = 50,
    top_p: float | None = None,
    do_sample: bool = True,
    avoid_identity: bool = True,
) -> str:
    """Causal baseline: replace selected tokens from their left context only.

    This isolates the contribution of bidirectional sparse diffusion from a cheaper
    "try the AR model again at uncertain positions" heuristic.
    """

    if not mask_plan.token_indices:
        return draft.full_text

    prompt_ids = tokenizer(draft.prompt, return_tensors="pt")["input_ids"][0].tolist()
    generated_ids = [token.token_id for token in draft.generated_tokens]
    full_ids = prompt_ids + generated_ids

    for generated_index in mask_plan.token_indices:
        absolute_position = len(prompt_ids) + generated_index
        if absolute_position <= 0 or absolute_position >= len(full_ids):
            continue

        prefix_ids = torch.tensor([full_ids[:absolute_position]], device=device)
        logits = model(input_ids=prefix_ids).logits[:, -1, :]

        if avoid_identity:
            logits[:, full_ids[absolute_position]] = -torch.inf

        replacement, _ = choose_from_logits(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
        )
        full_ids[absolute_position] = int(replacement.item())

    generated_text = tokenizer.decode(full_ids[len(prompt_ids) :], skip_special_tokens=True)
    return draft.prompt + generated_text
