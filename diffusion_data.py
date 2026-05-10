from __future__ import annotations

from typing import List, Tuple

import torch
from torch.utils.data import Dataset


class TokenSequenceDataset(Dataset):
    def __init__(
        self,
        token_ids: torch.Tensor,
        seq_len: int,
        stride: int | None = None,
        boundary_ids: list[int] | None = None,
        snap_to_boundary: bool = False,
        snap_window: int = 64,
    ):
        self.token_ids = token_ids.long().contiguous()
        self.seq_len = seq_len
        self.stride = stride or max(1, seq_len // 2)
        self.boundary_ids = set(boundary_ids or [])
        self.snap_to_boundary = snap_to_boundary and bool(self.boundary_ids)
        self.snap_window = snap_window

        self.max_start = max(0, len(self.token_ids) - self.seq_len)
        starts = list(range(0, self.max_start + 1, self.stride))
        if starts and starts[-1] != self.max_start:
            starts.append(self.max_start)
        elif not starts:
            starts = [0]

        if self.snap_to_boundary:
            starts = [self._snap_start(s) for s in starts]
            deduped = []
            prev = None
            for s in starts:
                if s != prev:
                    deduped.append(s)
                    prev = s
            starts = deduped

        self.starts = starts

    def __len__(self) -> int:
        return len(self.starts)

    def _snap_start(self, start: int) -> int:
        left = max(0, start - self.snap_window)
        right = min(self.max_start, start + self.snap_window)

        for j in range(start, right + 1):
            if int(self.token_ids[j].item()) in self.boundary_ids:
                return min(j + 1, self.max_start)

        for j in range(start, left - 1, -1):
            if int(self.token_ids[j].item()) in self.boundary_ids:
                return min(j + 1, self.max_start)

        return start

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = self.starts[idx]
        chunk = self.token_ids[start:start + self.seq_len]
        if len(chunk) < self.seq_len:
            pad = torch.zeros(self.seq_len - len(chunk), dtype=chunk.dtype)
            chunk = torch.cat([chunk, pad], dim=0)
        return chunk.long()


def _rand_float(generator: torch.Generator | None = None) -> float:
    return float(torch.rand((), generator=generator).item())


def _rand_int(low: int, high_exclusive: int, generator: torch.Generator | None = None) -> int:
    if high_exclusive <= low:
        return low
    return int(torch.randint(low, high_exclusive, (1,), generator=generator).item())


def _find_word_spans_1d(ids: torch.Tensor, boundary_ids: set[int], pad_id: int) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    start = None
    ids_list = ids.tolist()

    for i, tok in enumerate(ids_list):
        if tok == pad_id:
            break
        if tok in boundary_ids:
            if start is not None:
                spans.append((start, i))
                start = None
        else:
            if start is None:
                start = i

    if start is not None:
        valid_len = int(ids.ne(pad_id).sum().item())
        spans.append((start, valid_len))

    return spans


def _mask_word_spans(
    ids: torch.Tensor,
    boundary_ids: set[int],
    pad_id: int,
    mask_budget: int,
    generator: torch.Generator | None = None,
    word_span_ratio: float = 0.70,
    include_boundary_context: bool = True,
) -> torch.Tensor:
    seqlen = ids.size(0)
    mask = torch.zeros(seqlen, dtype=torch.bool)
    spans = _find_word_spans_1d(ids, boundary_ids=boundary_ids, pad_id=pad_id)

    if not spans or mask_budget <= 0:
        return mask

    target_word_tokens = max(1, int(round(mask_budget * word_span_ratio)))
    perm = torch.randperm(len(spans), generator=generator).tolist()

    for idx in perm:
        s, e = spans[idx]
        span_len = e - s
        if span_len <= 0:
            continue

        sub_s, sub_e = s, e

        if span_len >= 4 and _rand_float(generator) < 0.35:
            sub_len = _rand_int(max(2, span_len // 2), span_len + 1, generator)
            sub_s = _rand_int(s, e - sub_len + 1, generator)
            sub_e = sub_s + sub_len

        mask[sub_s:sub_e] = True

        if include_boundary_context:
            if sub_s - 1 >= 0 and int(ids[sub_s - 1].item()) in boundary_ids and _rand_float(generator) < 0.30:
                mask[sub_s - 1] = True
            if sub_e < seqlen and int(ids[sub_e].item()) in boundary_ids and _rand_float(generator) < 0.30:
                mask[sub_e] = True

        if int(mask.sum().item()) >= target_word_tokens:
            break

    return mask


def _mask_random_positions(
    ids: torch.Tensor,
    pad_id: int,
    current_mask: torch.Tensor,
    remaining_budget: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    mask = current_mask.clone()
    if remaining_budget <= 0:
        return mask

    candidates = ((ids != pad_id) & (~mask)).nonzero(as_tuple=False).flatten()
    if candidates.numel() == 0:
        return mask

    order = torch.randperm(candidates.numel(), generator=generator)
    chosen = candidates[order[: min(remaining_budget, candidates.numel())]]
    mask[chosen] = True
    return mask


def get_mask_schedule(step: int, max_steps: int) -> tuple[float, float]:
    progress = step / max(1, max_steps)
    if progress < 0.20:
        return 0.06, 0.14
    if progress < 0.70:
        return 0.08, 0.20
    return 0.10, 0.24


def make_diffusion_batch(
    clean_ids: torch.Tensor,
    mask_id: int,
    pad_id: int,
    boundary_ids: list[int],
    step: int = 0,
    max_steps: int = 10000,
    word_span_ratio: float = 0.70,
    return_mask: bool = False,
    fixed_mask_ratios: tuple[float, float] | None = None,
    generator_seed: int | None = None,
):
    bsz, seqlen = clean_ids.shape
    device = clean_ids.device
    boundary_ids_set = set(boundary_ids)

    gen = None
    if generator_seed is not None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(generator_seed)

    if fixed_mask_ratios is None:
        min_mask_ratio, max_mask_ratio = get_mask_schedule(step, max_steps)
    else:
        min_mask_ratio, max_mask_ratio = fixed_mask_ratios

    t_cpu = torch.rand((bsz,), generator=gen)
    mask_ratio_cpu = min_mask_ratio + (max_mask_ratio - min_mask_ratio) * (
        0.5 - 0.5 * torch.cos(torch.pi * t_cpu)
    )

    full_mask = torch.zeros((bsz, seqlen), dtype=torch.bool)

    for b in range(bsz):
        row = clean_ids[b].detach().cpu()
        valid_len = int(row.ne(pad_id).sum().item())
        if valid_len == 0:
            continue

        budget = max(1, int(round(valid_len * float(mask_ratio_cpu[b].item()))))
        row_valid = row[:valid_len]

        row_mask = _mask_word_spans(
            row_valid,
            boundary_ids=boundary_ids_set,
            pad_id=pad_id,
            mask_budget=budget,
            generator=gen,
            word_span_ratio=word_span_ratio,
            include_boundary_context=True,
        )

        used = int(row_mask.sum().item())
        remaining = max(0, budget - used)
        row_mask = _mask_random_positions(
            row_valid,
            pad_id=pad_id,
            current_mask=row_mask,
            remaining_budget=remaining,
            generator=gen,
        )

        full_mask[b, :valid_len] = row_mask

    full_mask = full_mask.to(device)
    t = t_cpu.to(device)

    corrupted = clean_ids.clone()
    corrupted[full_mask] = mask_id

    targets = clean_ids.clone()
    targets[~full_mask] = -100

    if return_mask:
        return corrupted, targets, t, full_mask
    return corrupted, targets, t


def make_block_denoise_batch(
    clean_ids: torch.Tensor,
    mask_id: int,
    pad_id: int,
    block_size: int = 16,
    step: int = 0,
    max_steps: int = 10000,
    return_mask: bool = False,
    fixed_mask_ratios: tuple[float, float] | None = None,
    generator_seed: int | None = None,
):
    bsz, seqlen = clean_ids.shape
    device = clean_ids.device
    gen = None
    if generator_seed is not None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(generator_seed)

    if fixed_mask_ratios is None:
        min_mask_ratio, max_mask_ratio = get_mask_schedule(step, max_steps)
    else:
        min_mask_ratio, max_mask_ratio = fixed_mask_ratios

    t_cpu = torch.rand((bsz,), generator=gen)
    mask_ratio_cpu = min_mask_ratio + (max_mask_ratio - min_mask_ratio) * (
        0.5 - 0.5 * torch.cos(torch.pi * t_cpu)
    )

    full_mask = torch.zeros((bsz, seqlen), dtype=torch.bool)
    n_blocks = seqlen // block_size

    for b in range(bsz):
        row = clean_ids[b].detach().cpu()
        valid_len = int(row.ne(pad_id).sum().item())
        if valid_len == 0:
            continue

        valid_blocks = max(1, (valid_len + block_size - 1) // block_size)
        target_tokens = max(1, int(round(valid_len * float(mask_ratio_cpu[b].item()))))
        target_blocks = max(1, min(valid_blocks, (target_tokens + block_size - 1) // block_size))

        order = torch.randperm(valid_blocks, generator=gen)
        chosen = order[:target_blocks]
        for block_idx in chosen.tolist():
            start = block_idx * block_size
            end = min(start + block_size, valid_len)
            full_mask[b, start:end] = True

        current = int(full_mask[b].sum().item())
        if current > target_tokens:
            masked_positions = full_mask[b, :valid_len].nonzero(as_tuple=False).flatten()
            keep = torch.randperm(masked_positions.numel(), generator=gen)[:target_tokens]
            next_mask = torch.zeros(valid_len, dtype=torch.bool)
            next_mask[masked_positions[keep]] = True
            full_mask[b, :valid_len] = next_mask
        elif current < target_tokens:
            candidates = ((row[:valid_len] != pad_id) & (~full_mask[b, :valid_len])).nonzero(as_tuple=False).flatten()
            if candidates.numel() > 0:
                extra = candidates[torch.randperm(candidates.numel(), generator=gen)[: target_tokens - current]]
                full_mask[b, extra] = True

    full_mask = full_mask.to(device)
    t = t_cpu.to(device)

    corrupted = clean_ids.clone()
    corrupted[full_mask] = mask_id

    targets = clean_ids.clone()
    targets[~full_mask] = -100

    if return_mask:
        return corrupted, targets, t, full_mask
    return corrupted, targets, t


def make_demo_diffusion_example(
    clean_ids: torch.Tensor,
    mask_id: int,
    pad_id: int,
    boundary_ids: list[int],
    step: int = 0,
    max_steps: int = 10000,
    generator_seed: int | None = None,
) -> dict:
    clean_batch = clean_ids.unsqueeze(0)
    corrupted, _, t, full_mask = make_diffusion_batch(
        clean_batch,
        mask_id=mask_id,
        pad_id=pad_id,
        boundary_ids=boundary_ids,
        step=step,
        max_steps=max_steps,
        return_mask=True,
        generator_seed=generator_seed,
    )
    return {
        "clean_ids": clean_batch[0],
        "corrupted_ids": corrupted[0],
        "mask": full_mask[0],
        "t": t[0],
    }


def make_prefix_next_span_batch(
    clean_ids: torch.Tensor,
    mask_id: int,
    pad_id: int,
    span_len: int = 1,
    min_context_len: int = 128,
    max_context_len: int | None = 256,
    generator_seed: int | None = None,
):
    """
    Prefix continuation objective that only asks the model to predict the next
    small span after a visible prefix.

    Visible:
        clean_ids[:, :context_len]

    Hidden:
        clean_ids[:, context_len:valid_len] are masked so the model only sees
        left context during the forward pass.

    Loss:
        clean_ids[:, context_len:context_len + span_len]
    """
    bsz, seqlen = clean_ids.shape
    device = clean_ids.device
    gen = None
    if generator_seed is not None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(generator_seed)

    corrupted = clean_ids.clone()
    targets = torch.full_like(clean_ids, -100)

    for b in range(bsz):
        row = clean_ids[b]
        valid_len = int(row.ne(pad_id).sum().item())
        if valid_len <= 1:
            continue

        effective_min_context_len = min(min_context_len, max(1, valid_len - span_len))
        available_for_target = valid_len - effective_min_context_len
        if available_for_target <= 0:
            continue

        actual_span_len = min(span_len, available_for_target)
        if actual_span_len <= 0:
            continue

        context_upper = valid_len - actual_span_len
        if max_context_len is not None:
            context_upper = min(context_upper, max_context_len)

        if context_upper <= effective_min_context_len:
            context_len = effective_min_context_len
        else:
            context_len = _rand_int(effective_min_context_len, context_upper + 1, gen)

        target_end = min(valid_len, context_len + actual_span_len)

        targets[b, context_len:target_end] = clean_ids[b, context_len:target_end]
        corrupted[b, context_len:valid_len] = mask_id
        if valid_len < seqlen:
            corrupted[b, valid_len:] = pad_id
            targets[b, valid_len:] = -100

    t = torch.full((bsz,), 0.25, device=device)
    return corrupted, targets, t


def make_prefix_lm_batch(
    clean_ids: torch.Tensor,
    mask_id: int,
    pad_id: int,
    tail_len: int = 1,
    min_context_len: int = 128,
    max_context_len: int | None = 256,
    generator_seed: int | None = None,
):
    return make_prefix_next_span_batch(
        clean_ids=clean_ids,
        mask_id=mask_id,
        pad_id=pad_id,
        span_len=tail_len,
        min_context_len=min_context_len,
        max_context_len=max_context_len,
        generator_seed=generator_seed,
    )


def compute_span_metrics_from_mask(
    clean_ids: torch.Tensor,
    pred_ids: torch.Tensor,
    full_mask: torch.Tensor,
    pad_id: int,
    boundary_ids: list[int],
) -> dict:
    boundary_ids_set = set(boundary_ids)

    total_spans = 0
    full_word_hits = 0
    span_recovery_sum = 0.0

    bsz, _ = clean_ids.shape

    for b in range(bsz):
        row_clean = clean_ids[b].cpu()
        row_pred = pred_ids[b].cpu()
        row_mask = full_mask[b].cpu()

        spans = _find_word_spans_1d(row_clean, boundary_ids_set, pad_id)
        for s, e in spans:
            span_mask = row_mask[s:e]
            if not span_mask.any():
                continue

            total_spans += 1
            clean_span = row_clean[s:e]
            pred_span = row_pred[s:e]

            correct = (clean_span == pred_span).float()
            span_recovery_sum += float(correct.mean().item())

            if bool(correct.all().item()):
                full_word_hits += 1

    return {
        "whole_word_recovery_rate": full_word_hits / max(1, total_spans),
        "avg_span_recovery_ratio": span_recovery_sum / max(1, total_spans),
        "num_eval_spans": total_spans,
    }


def compute_block_metrics_from_mask(
    clean_ids: torch.Tensor,
    pred_ids: torch.Tensor,
    full_mask: torch.Tensor,
    pad_id: int,
    block_size: int,
    logits: torch.Tensor | None = None,
) -> dict:
    bsz, seqlen = clean_ids.shape
    n_blocks = (seqlen + block_size - 1) // block_size
    full_block_total = 0
    full_block_hits = 0
    mixed_block_total = 0
    mixed_block_hits = 0
    wrong_conf_sum = 0.0
    wrong_conf_count = 0

    probs = torch.softmax(logits, dim=-1) if logits is not None else None

    for b in range(bsz):
        valid = clean_ids[b].ne(pad_id)
        for block_idx in range(n_blocks):
            start = block_idx * block_size
            end = min(start + block_size, seqlen)
            valid_block = valid[start:end]
            mask_block = full_mask[b, start:end] & valid_block
            masked = int(mask_block.sum().item())
            if masked == 0:
                continue

            correct = (pred_ids[b, start:end] == clean_ids[b, start:end]) | (~mask_block)
            masked_correct = correct[mask_block]
            exact = bool(masked_correct.all().item())

            if masked == int(valid_block.sum().item()):
                full_block_total += 1
                full_block_hits += int(exact)
            else:
                mixed_block_total += 1
                mixed_block_hits += int(exact)

        if probs is not None:
            wrong = full_mask[b] & valid & pred_ids[b].ne(clean_ids[b])
            if bool(wrong.any().item()):
                pred_conf = probs[b].gather(-1, pred_ids[b].unsqueeze(-1)).squeeze(-1)
                wrong_conf_sum += float(pred_conf[wrong].sum().item())
                wrong_conf_count += int(wrong.sum().item())

    return {
        "exact_recovery_full_block": full_block_hits / max(1, full_block_total),
        "exact_recovery_mixed_block": mixed_block_hits / max(1, mixed_block_total),
        "mean_confidence_on_wrong": wrong_conf_sum / max(1, wrong_conf_count),
        "num_full_blocks": full_block_total,
        "num_mixed_blocks": mixed_block_total,
    }
