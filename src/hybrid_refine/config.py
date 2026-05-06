from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class DraftConfig:
    model_name: str = "gpt2"
    max_new_tokens: int = 64
    temperature: float = 1.0
    top_k: int | None = 50
    top_p: float | None = None
    do_sample: bool = True
    seed: int | None = 0
    device: str | None = None


@dataclass(slots=True)
class MaskingConfig:
    confidence_threshold: float | None = 0.08
    mask_fraction: float | None = None
    min_masks: int = 1
    max_masks: int | None = None
    include_prompt: bool = False


@dataclass(slots=True)
class RefinementConfig:
    model_name: str = "distilroberta-base"
    diffusion_steps: int = 6
    temperature: float = 1.0
    top_k: int | None = 50
    top_p: float | None = None
    do_sample: bool = False
    seed: int | None = 0
    device: str | None = None


@dataclass(slots=True)
class EvaluationConfig:
    dataset: str = "wikitext"
    dataset_config: str = "wikitext-103-v1"
    split: str = "validation"
    limit: int = 25
    prompt_chars: int = 220
    min_text_chars: int = 400
