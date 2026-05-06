from __future__ import annotations

from collections.abc import Iterator


def iter_text_prompts(
    *,
    dataset: str,
    dataset_config: str | None,
    split: str,
    limit: int,
    prompt_chars: int,
    min_text_chars: int,
) -> Iterator[str]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The datasets package is required for evaluation. Install with `pip install -e .`."
        ) from exc

    ds = load_dataset(dataset, dataset_config, split=split)
    yielded = 0
    for item in ds:
        text = str(item.get("text", "")).strip()
        if len(text) < min_text_chars:
            continue
        prompt = text[:prompt_chars].rstrip()
        if prompt:
            yield prompt
            yielded += 1
        if yielded >= limit:
            break
