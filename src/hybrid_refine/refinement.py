from __future__ import annotations

import math
import time

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from hybrid_refine.config import RefinementConfig
from hybrid_refine.masking import mask_text_by_spans, merge_spans
from hybrid_refine.sampling import choose_from_logits, resolve_device, set_seed
from hybrid_refine.types import MaskPlan, RefinementResult


class SparseMaskedDiffusionRefiner:
    def __init__(self, config: RefinementConfig):
        self.config = config
        set_seed(config.seed)
        self.device = resolve_device(config.device)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
        if self.tokenizer.mask_token_id is None:
            raise ValueError(f"{config.model_name} does not provide a mask token")
        self.model = AutoModelForMaskedLM.from_pretrained(config.model_name)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def refine(self, text: str, mask_plan: MaskPlan) -> RefinementResult:
        started = time.perf_counter()
        masked_text = mask_text_by_spans(text, mask_plan.char_spans, self.tokenizer.mask_token)

        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=True,
        )
        offset_mapping = encoded.pop("offset_mapping")[0].tolist()
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        sparse_positions = positions_overlapping_spans(offset_mapping, mask_plan.char_spans)
        if not sparse_positions:
            return RefinementResult(
                original_text=text,
                masked_text=masked_text,
                refined_text=text,
                refined_token_positions=[],
                steps=0,
                runtime_seconds=time.perf_counter() - started,
                step_history=[],
            )

        mask_id = self.tokenizer.mask_token_id
        for position in sparse_positions:
            input_ids[0, position] = mask_id

        active = set(sparse_positions)
        history: list[dict[str, int | float]] = []
        total_steps = max(1, self.config.diffusion_steps)

        for step in range(total_steps):
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits[0]

            active_list = sorted(active)
            candidate_rows = logits[active_list, :]
            chosen_ids, probabilities = choose_from_logits(
                candidate_rows,
                temperature=self.config.temperature,
                top_k=self.config.top_k,
                top_p=self.config.top_p,
                do_sample=self.config.do_sample,
            )

            remaining_steps = total_steps - step
            commit_count = len(active_list) if remaining_steps == 1 else max(
                1, math.ceil(len(active_list) / remaining_steps)
            )
            ranked_local = torch.argsort(probabilities, descending=True).tolist()[:commit_count]

            committed = 0
            mean_confidence = float(probabilities.mean().item()) if len(active_list) else 0.0
            for local_idx in ranked_local:
                position = active_list[local_idx]
                input_ids[0, position] = chosen_ids[local_idx]
                active.remove(position)
                committed += 1

            history.append(
                {
                    "step": step + 1,
                    "active_before": len(active_list),
                    "committed": committed,
                    "active_after": len(active),
                    "mean_candidate_confidence": mean_confidence,
                }
            )

            if not active:
                break

        refined_text = reconstruct_sparse_text(
            text=text,
            spans=mask_plan.char_spans,
            offset_mapping=offset_mapping,
            input_ids=input_ids[0].detach().cpu().tolist(),
            tokenizer=self.tokenizer,
        )
        return RefinementResult(
            original_text=text,
            masked_text=masked_text,
            refined_text=refined_text,
            refined_token_positions=sparse_positions,
            steps=len(history),
            runtime_seconds=time.perf_counter() - started,
            step_history=history,
        )


def positions_overlapping_spans(
    offset_mapping: list[tuple[int, int]] | list[list[int]],
    spans: list[tuple[int, int]],
) -> list[int]:
    positions: list[int] = []
    for position, pair in enumerate(offset_mapping):
        token_start, token_end = int(pair[0]), int(pair[1])
        if token_end <= token_start:
            continue
        for span_start, span_end in spans:
            if token_start < span_end and token_end > span_start:
                positions.append(position)
                break
    return positions


def reconstruct_sparse_text(
    *,
    text: str,
    spans: list[tuple[int, int]],
    offset_mapping: list[tuple[int, int]] | list[list[int]],
    input_ids: list[int],
    tokenizer,
) -> str:
    """Rebuild text while preserving all unmasked characters exactly."""

    merged = merge_spans(spans)
    if not merged:
        return text

    pieces: list[str] = []
    cursor = 0
    for span_start, span_end in merged:
        pieces.append(text[cursor:span_start])
        positions = positions_overlapping_spans(offset_mapping, [(span_start, span_end)])
        replacement_ids = [input_ids[position] for position in positions]
        replacement = tokenizer.decode(
            replacement_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        pieces.append(replacement if replacement else text[span_start:span_end])
        cursor = span_end
    pieces.append(text[cursor:])
    return "".join(pieces)
