from __future__ import annotations

import math
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from hybrid_refine.sampling import resolve_device


class AutoregressiveScorer:
    def __init__(self, model_name: str = "gpt2", device: str | None = None):
        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @torch.no_grad()
    def score_text(
        self,
        text: str,
        *,
        target_start_char: int = 0,
        spans: list[tuple[int, int]] | None = None,
    ) -> dict[str, float | int]:
        started = time.perf_counter()
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=True,
        )
        offsets = encoded.pop("offset_mapping")[0].tolist()
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        if input_ids.shape[1] < 2:
            return {
                "nll": 0.0,
                "perplexity": 1.0,
                "tokens": 0,
                "runtime_seconds": time.perf_counter() - started,
            }

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, :-1, :]
        labels = input_ids[:, 1:]
        log_probs = torch.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)[0]

        selected_log_probs: list[float] = []
        for shifted_idx, log_prob in enumerate(token_log_probs.tolist(), start=1):
            token_start, token_end = offsets[shifted_idx]
            if token_end <= token_start:
                continue
            if token_end <= target_start_char:
                continue
            if spans is not None and not _overlaps_any((token_start, token_end), spans):
                continue
            selected_log_probs.append(float(log_prob))

        if not selected_log_probs:
            return {
                "nll": 0.0,
                "perplexity": 1.0,
                "tokens": 0,
                "runtime_seconds": time.perf_counter() - started,
            }

        nll = -sum(selected_log_probs) / len(selected_log_probs)
        return {
            "nll": nll,
            "perplexity": math.exp(min(50.0, nll)),
            "tokens": len(selected_log_probs),
            "runtime_seconds": time.perf_counter() - started,
        }


def _overlaps_any(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(start < other_end and end > other_start for other_start, other_end in spans)


def summarize_metric_rows(rows: list[dict[str, float | int | str | None]]) -> dict[str, float]:
    numeric: dict[str, list[float]] = {}
    for row in rows:
        for key, value in row.items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                numeric.setdefault(key, []).append(float(value))
    return {f"mean_{key}": sum(values) / len(values) for key, values in numeric.items() if values}
