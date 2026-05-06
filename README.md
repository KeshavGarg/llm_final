# Hybrid Autoregressive-Diffusion Refinement

This project implements a proof-of-concept decoding pipeline where:

1. GPT-2 generates a left-to-right draft and records token probabilities.
2. Low-confidence generated tokens are selected by threshold or top-fraction masking.
3. A masked language model performs sparse iterative denoising over only those uncertain spans.
4. Evaluation compares autoregressive perplexity before and after refinement, masked-span likelihood, edit rate, and runtime.

The implementation is modular so generation, masking, refinement, evaluation, and ablations can be swapped independently.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The first real run downloads HuggingFace weights unless they are already cached.

## Quick Generation

```bash
hybrid-refine generate \
  --prompt "The history of artificial intelligence began" \
  --max-new-tokens 64 \
  --confidence-threshold 0.08 \
  --diffusion-steps 6
```

Useful model defaults:

- Autoregressive model: `gpt2`
- Refinement model: `distilroberta-base`

`distilroberta-base` is used for refinement because it is a bidirectional masked language model with a real mask token. GPT-2 tokens are mapped to character spans, and those spans are then mapped onto the refinement tokenizer.

## Evaluation

Run a small WikiText-103 validation experiment:

```bash
hybrid-refine evaluate \
  --dataset wikitext \
  --dataset-config wikitext-103-v1 \
  --split validation \
  --limit 25 \
  --prompt-chars 220 \
  --max-new-tokens 64 \
  --confidence-threshold 0.08 \
  --output runs/eval.jsonl
```

Add the causal top-k resampling baseline:

```bash
hybrid-refine evaluate --limit 25 --resample-baseline --output runs/eval_with_baseline.jsonl
```

Run masking-threshold ablations:

```bash
hybrid-refine ablate \
  --limit 20 \
  --thresholds 0.03,0.05,0.08,0.12 \
  --mask-fractions 0.05,0.10,0.20 \
  --output runs/ablation.json
```

## Design Notes

This is a sparse editor, not a full diffusion language model. Only selected uncertain positions are replaced and iteratively denoised; unmasked text remains fixed. The portable HuggingFace masked-LM backend still performs full transformer forwards internally, because common bidirectional encoder models do not expose a KV-cache interface equivalent to causal decoding. The code isolates sparse update positions and reports sparse compute proxies (`masked_fraction`, `updated_positions`, and runtime), making it suitable for controlled project experiments and future replacement with a custom sparse-attention denoiser.

## Project Layout

```text
src/hybrid_refine/
  cli.py              Command-line interface
  config.py           Experiment dataclasses
  data.py             WikiText loading and prompt sampling
  draft.py            GPT-2 draft generation with token probabilities
  masking.py          Low-confidence token/span selection
  metrics.py          Perplexity and likelihood-delta metrics
  baselines.py        No-refinement and AR top-k resampling comparisons
  pipeline.py         End-to-end orchestration
  refinement.py       Sparse masked diffusion refinement
  sampling.py         Shared sampling utilities
  types.py            Typed result containers
tests/
  test_masking.py
  test_refinement.py
  test_metrics.py
```

## Limitations

- The AR and refinement models use different tokenizers. Low-confidence GPT-2 tokens are transferred through character-span alignment.
- Refinement quality depends on the masked LM. A small RoBERTa-style editor is practical for a class-scale proof of concept, but it is not instruction tuned.
- The current backend updates sparse positions but does not implement custom sparse transformer kernels or true bidirectional KV reuse.
