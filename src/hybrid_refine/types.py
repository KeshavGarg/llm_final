from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class TokenRecord:
    token_id: int
    text: str
    probability: float
    start_char: int
    end_char: int


@dataclass(slots=True)
class DraftResult:
    prompt: str
    generated_text: str
    full_text: str
    generated_tokens: list[TokenRecord]
    runtime_seconds: float


@dataclass(slots=True)
class MaskPlan:
    token_indices: list[int]
    char_spans: list[tuple[int, int]]
    threshold: float | None
    mask_fraction: float

    @property
    def masked_count(self) -> int:
        return len(self.token_indices)


@dataclass(slots=True)
class RefinementResult:
    original_text: str
    masked_text: str
    refined_text: str
    refined_token_positions: list[int]
    steps: int
    runtime_seconds: float
    step_history: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class PipelineResult:
    draft: DraftResult
    mask_plan: MaskPlan
    refinement: RefinementResult
    metrics: dict[str, float | int | str | None]
