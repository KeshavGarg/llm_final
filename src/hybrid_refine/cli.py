from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from hybrid_refine.config import DraftConfig, MaskingConfig, RefinementConfig
from hybrid_refine.data import iter_text_prompts
from hybrid_refine.metrics import summarize_metric_rows
from hybrid_refine.pipeline import HybridRefinementPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid AR + sparse masked diffusion refinement")
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_generate_parser(subparsers)
    add_evaluate_parser(subparsers)
    add_ablate_parser(subparsers)
    args = parser.parse_args()

    if args.command == "generate":
        run_generate(args)
    elif args.command == "evaluate":
        run_evaluate(args)
    elif args.command == "ablate":
        run_ablate(args)
    else:
        raise ValueError(args.command)


def add_shared_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ar-model", default="gpt2")
    parser.add_argument("--refiner-model", default="distilroberta-base")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--confidence-threshold", type=float, default=0.08)
    parser.add_argument("--mask-fraction", type=float, default=None)
    parser.add_argument("--min-masks", type=int, default=1)
    parser.add_argument("--max-masks", type=int, default=None)
    parser.add_argument("--diffusion-steps", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=0)


def add_generate_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("generate", help="Generate and refine one prompt")
    add_shared_model_args(parser)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--no-metrics", action="store_true")
    parser.add_argument("--resample-baseline", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print machine-readable output")


def add_evaluate_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("evaluate", help="Evaluate on a dataset split")
    add_shared_model_args(parser)
    parser.add_argument("--dataset", default="wikitext")
    parser.add_argument("--dataset-config", default="wikitext-103-v1")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--prompt-chars", type=int, default=220)
    parser.add_argument("--min-text-chars", type=int, default=400)
    parser.add_argument("--output", default=None)
    parser.add_argument("--resample-baseline", action="store_true")


def add_ablate_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("ablate", help="Run threshold and mask-fraction ablations")
    add_shared_model_args(parser)
    parser.add_argument("--dataset", default="wikitext")
    parser.add_argument("--dataset-config", default="wikitext-103-v1")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--prompt-chars", type=int, default=220)
    parser.add_argument("--min-text-chars", type=int, default=400)
    parser.add_argument("--thresholds", default="0.03,0.05,0.08,0.12")
    parser.add_argument("--mask-fractions", default="")
    parser.add_argument("--output", default="runs/ablation.json")


def build_pipeline(args: argparse.Namespace) -> HybridRefinementPipeline:
    top_k = args.top_k if args.top_k and args.top_k > 0 else None
    draft_config = DraftConfig(
        model_name=args.ar_model,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
        top_p=args.top_p,
        do_sample=not args.greedy,
        seed=args.seed,
        device=args.device,
    )
    masking_config = MaskingConfig(
        confidence_threshold=args.confidence_threshold,
        mask_fraction=args.mask_fraction,
        min_masks=args.min_masks,
        max_masks=args.max_masks,
    )
    refinement_config = RefinementConfig(
        model_name=args.refiner_model,
        diffusion_steps=args.diffusion_steps,
        temperature=args.temperature,
        top_k=top_k,
        top_p=args.top_p,
        do_sample=not args.greedy,
        seed=args.seed,
        device=args.device,
    )
    return HybridRefinementPipeline(draft_config, masking_config, refinement_config)


def run_generate(args: argparse.Namespace) -> None:
    pipeline = build_pipeline(args)
    result = pipeline.run(
        args.prompt,
        compute_metrics=not args.no_metrics,
        compute_resample_baseline=args.resample_baseline,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "prompt": result.draft.prompt,
                    "draft": result.draft.full_text,
                    "masked": result.refinement.masked_text,
                    "refined": result.refinement.refined_text,
                    "metrics": result.metrics,
                    "mask_spans": result.mask_plan.char_spans,
                    "step_history": result.refinement.step_history,
                },
                indent=2,
            )
        )
        return

    print("\nDRAFT\n" + result.draft.full_text)
    print("\nMASKED\n" + result.refinement.masked_text)
    print("\nREFINED\n" + result.refinement.refined_text)
    print("\nMETRICS")
    for key, value in result.metrics.items():
        print(f"{key}: {value}")


def run_evaluate(args: argparse.Namespace) -> None:
    pipeline = build_pipeline(args)
    prompts = iter_text_prompts(
        dataset=args.dataset,
        dataset_config=args.dataset_config,
        split=args.split,
        limit=args.limit,
        prompt_chars=args.prompt_chars,
        min_text_chars=args.min_text_chars,
    )
    rows = []
    output_path = Path(args.output) if args.output else None
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    output_file = output_path.open("w", encoding="utf-8") if output_path else None
    try:
        for prompt in tqdm(prompts, total=args.limit, desc="evaluating"):
            result = pipeline.run(
                prompt,
                compute_metrics=True,
                compute_resample_baseline=args.resample_baseline,
            )
            row = dict(result.metrics)
            row["prompt"] = prompt
            row["draft"] = result.draft.full_text
            row["refined"] = result.refinement.refined_text
            rows.append(row)
            if output_file:
                output_file.write(json.dumps(row) + "\n")
                output_file.flush()
    finally:
        if output_file:
            output_file.close()

    print(json.dumps(summarize_metric_rows(rows), indent=2))


def run_ablate(args: argparse.Namespace) -> None:
    thresholds = parse_float_list(args.thresholds)
    fractions = parse_float_list(args.mask_fractions)
    settings: list[tuple[float | None, float | None]] = [(threshold, None) for threshold in thresholds]
    settings.extend((None, fraction) for fraction in fractions)

    all_results = []
    for threshold, fraction in settings:
        args.confidence_threshold = threshold
        args.mask_fraction = fraction
        pipeline = build_pipeline(args)
        rows = []
        prompts = iter_text_prompts(
            dataset=args.dataset,
            dataset_config=args.dataset_config,
            split=args.split,
            limit=args.limit,
            prompt_chars=args.prompt_chars,
            min_text_chars=args.min_text_chars,
        )
        label = f"threshold={threshold}" if threshold is not None else f"fraction={fraction}"
        for prompt in tqdm(prompts, total=args.limit, desc=label):
            rows.append(pipeline.run(prompt, compute_metrics=True).metrics)
        all_results.append(
            {
                "confidence_threshold": threshold,
                "mask_fraction": fraction,
                "summary": summarize_metric_rows(rows),
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(json.dumps(all_results, indent=2))


def parse_float_list(value: str) -> list[float]:
    if not value.strip():
        return []
    return [float(part.strip()) for part in value.split(",") if part.strip()]


if __name__ == "__main__":
    main()
