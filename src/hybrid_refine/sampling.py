from __future__ import annotations

import math

import torch


def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def filter_logits(
    logits: torch.Tensor,
    *,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    filtered = logits.clone()

    if top_k is not None and top_k > 0 and top_k < filtered.shape[-1]:
        values, _ = torch.topk(filtered, top_k, dim=-1)
        cutoff = values[..., -1, None]
        filtered = torch.where(filtered < cutoff, torch.full_like(filtered, -math.inf), filtered)

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -math.inf)
        filtered = torch.full_like(filtered, -math.inf)
        filtered.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)

    return filtered


def choose_from_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    do_sample: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    scaled = logits / temperature
    filtered = filter_logits(scaled, top_k=top_k, top_p=top_p)
    probs = torch.softmax(filtered, dim=-1)

    if do_sample:
        token = torch.multinomial(probs, num_samples=1).squeeze(-1)
    else:
        token = torch.argmax(probs, dim=-1)

    probability = probs.gather(dim=-1, index=token.unsqueeze(-1)).squeeze(-1)
    return token, probability
