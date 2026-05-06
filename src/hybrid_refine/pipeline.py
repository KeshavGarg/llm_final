from __future__ import annotations

from hybrid_refine.baselines import topk_resample_low_confidence_tokens
from hybrid_refine.config import DraftConfig, MaskingConfig, RefinementConfig
from hybrid_refine.draft import AutoregressiveDraftGenerator
from hybrid_refine.masking import build_mask_plan
from hybrid_refine.metrics import AutoregressiveScorer
from hybrid_refine.refinement import SparseMaskedDiffusionRefiner
from hybrid_refine.types import PipelineResult


class HybridRefinementPipeline:
    def __init__(
        self,
        draft_config: DraftConfig | None = None,
        masking_config: MaskingConfig | None = None,
        refinement_config: RefinementConfig | None = None,
        *,
        scorer_model_name: str | None = None,
    ):
        self.draft_config = draft_config or DraftConfig()
        self.masking_config = masking_config or MaskingConfig()
        self.refinement_config = refinement_config or RefinementConfig()
        self.generator = AutoregressiveDraftGenerator(self.draft_config)
        self.refiner = SparseMaskedDiffusionRefiner(self.refinement_config)
        self.scorer = AutoregressiveScorer(
            scorer_model_name or self.draft_config.model_name,
            device=self.draft_config.device,
        )

    def run(
        self,
        prompt: str,
        *,
        compute_metrics: bool = True,
        compute_resample_baseline: bool = False,
    ) -> PipelineResult:
        draft = self.generator.generate(prompt)
        mask_plan = build_mask_plan(draft, self.masking_config)
        refinement = self.refiner.refine(draft.full_text, mask_plan)

        metrics: dict[str, float | int | str | None] = {
            "prompt_chars": len(prompt),
            "draft_chars": len(draft.full_text),
            "refined_chars": len(refinement.refined_text),
            "generated_tokens": len(draft.generated_tokens),
            "masked_tokens": mask_plan.masked_count,
            "masked_fraction": mask_plan.mask_fraction,
            "refiner_positions": len(refinement.refined_token_positions),
            "draft_runtime_seconds": draft.runtime_seconds,
            "refine_runtime_seconds": refinement.runtime_seconds,
        }

        if compute_metrics:
            target_start = len(prompt)
            draft_score = self.scorer.score_text(draft.full_text, target_start_char=target_start)
            refined_score = self.scorer.score_text(
                refinement.refined_text,
                target_start_char=min(target_start, len(refinement.refined_text)),
            )
            draft_mask_score = self.scorer.score_text(
                draft.full_text,
                target_start_char=target_start,
                spans=mask_plan.char_spans,
            )
            refined_mask_score = self.scorer.score_text(
                refinement.refined_text,
                target_start_char=min(target_start, len(refinement.refined_text)),
                spans=mask_plan.char_spans,
            )

            metrics.update(
                {
                    "draft_nll": float(draft_score["nll"]),
                    "draft_ppl": float(draft_score["perplexity"]),
                    "refined_nll": float(refined_score["nll"]),
                    "refined_ppl": float(refined_score["perplexity"]),
                    "masked_draft_nll": float(draft_mask_score["nll"]),
                    "masked_refined_nll": float(refined_mask_score["nll"]),
                    "masked_nll_delta": float(draft_mask_score["nll"])
                    - float(refined_mask_score["nll"]),
                    "overall_nll_delta": float(draft_score["nll"]) - float(refined_score["nll"]),
                }
            )

            if compute_resample_baseline:
                resampled_text = topk_resample_low_confidence_tokens(
                    draft=draft,
                    mask_plan=mask_plan,
                    model=self.generator.model,
                    tokenizer=self.generator.tokenizer,
                    device=self.generator.device,
                    temperature=self.draft_config.temperature,
                    top_k=self.draft_config.top_k,
                    top_p=self.draft_config.top_p,
                    do_sample=self.draft_config.do_sample,
                )
                resampled_score = self.scorer.score_text(
                    resampled_text,
                    target_start_char=min(target_start, len(resampled_text)),
                )
                resampled_mask_score = self.scorer.score_text(
                    resampled_text,
                    target_start_char=min(target_start, len(resampled_text)),
                    spans=mask_plan.char_spans,
                )
                metrics.update(
                    {
                        "resample_baseline_text": resampled_text,
                        "resample_nll": float(resampled_score["nll"]),
                        "resample_ppl": float(resampled_score["perplexity"]),
                        "masked_resample_nll": float(resampled_mask_score["nll"]),
                        "resample_overall_nll_delta": float(draft_score["nll"])
                        - float(resampled_score["nll"]),
                        "resample_masked_nll_delta": float(draft_mask_score["nll"])
                        - float(resampled_mask_score["nll"]),
                    }
                )

        return PipelineResult(
            draft=draft,
            mask_plan=mask_plan,
            refinement=refinement,
            metrics=metrics,
        )
