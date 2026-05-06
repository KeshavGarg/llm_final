from __future__ import annotations

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from hybrid_refine.config import DraftConfig
from hybrid_refine.sampling import choose_from_logits, resolve_device, set_seed
from hybrid_refine.types import DraftResult, TokenRecord


class AutoregressiveDraftGenerator:
    def __init__(self, config: DraftConfig):
        self.config = config
        set_seed(config.seed)
        self.device = resolve_device(config.device)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(config.model_name)
        self.model.to(self.device)
        self.model.eval()

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @torch.no_grad()
    def generate(self, prompt: str) -> DraftResult:
        started = time.perf_counter()
        encoded = self.tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        past_key_values = None
        full_attention_mask = attention_mask
        generated_ids: list[int] = []
        generated_probs: list[float] = []

        for step in range(self.config.max_new_tokens):
            if step == 0:
                model_input = input_ids
                model_attention = full_attention_mask
            else:
                model_input = next_token[:, None]
                model_attention = full_attention_mask

            outputs = self.model(
                input_ids=model_input,
                attention_mask=model_attention,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
            next_token, next_prob = choose_from_logits(
                logits,
                temperature=self.config.temperature,
                top_k=self.config.top_k,
                top_p=self.config.top_p,
                do_sample=self.config.do_sample,
            )

            token_id = int(next_token.item())
            generated_ids.append(token_id)
            generated_probs.append(float(next_prob.item()))

            if token_id == self.tokenizer.eos_token_id:
                break

            full_attention_mask = torch.cat(
                [full_attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=self.device)],
                dim=-1,
            )

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        full_text = prompt + generated_text
        records = self._records_from_generated_ids(prompt, generated_ids, generated_probs)

        return DraftResult(
            prompt=prompt,
            generated_text=generated_text,
            full_text=full_text,
            generated_tokens=records,
            runtime_seconds=time.perf_counter() - started,
        )

    def _records_from_generated_ids(
        self,
        prompt: str,
        generated_ids: list[int],
        generated_probs: list[float],
    ) -> list[TokenRecord]:
        records: list[TokenRecord] = []
        cursor = len(prompt)
        prefix_ids: list[int] = []

        for token_id, probability in zip(generated_ids, generated_probs, strict=True):
            previous = self.tokenizer.decode(prefix_ids, skip_special_tokens=True)
            prefix_ids.append(token_id)
            current = self.tokenizer.decode(prefix_ids, skip_special_tokens=True)
            piece = current[len(previous) :]
            start = cursor
            end = cursor + len(piece)
            records.append(
                TokenRecord(
                    token_id=token_id,
                    text=piece,
                    probability=probability,
                    start_char=start,
                    end_char=end,
                )
            )
            cursor = end

        return records
