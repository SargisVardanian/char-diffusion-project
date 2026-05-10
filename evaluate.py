from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from diffusion_data import (
    TokenSequenceDataset,
    compute_block_metrics_from_mask,
    compute_span_metrics_from_mask,
    make_block_denoise_batch,
    make_diffusion_batch,
)
from model import DiffusionConfig, DiffusionTransformer, remap_block_word_checkpoint_state


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_model_config(model: DiffusionTransformer) -> DiffusionConfig:
    base_model = getattr(model, "module", model)
    cfg = getattr(base_model, "cfg", None)
    if cfg is None:
        cfg = getattr(base_model, "config", None)
    if cfg is None:
        raise AttributeError("Model does not expose configuration as .cfg or .config")
    return cfg


@torch.no_grad()
def evaluate(
    model: DiffusionTransformer,
    loader: DataLoader,
    device: torch.device,
    mask_id: int,
    pad_id: int,
    boundary_ids: list[int],
    step: int,
    max_steps: int,
    eval_seed: int = 12345,
    max_batches: int | None = None,
):
    model.eval()
    cfg = get_model_config(model)

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    total_batches = 0

    aux_metric_1_sum = 0.0
    aux_metric_2_sum = 0.0
    aux_metric_3_sum = 0.0
    aux_batches = 0

    for i, clean_ids in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break

        clean_ids = clean_ids.to(device, non_blocking=False)

        if cfg.frontend_type == "block_word":
            corrupted, targets, t, full_mask = make_block_denoise_batch(
                clean_ids,
                mask_id=mask_id,
                pad_id=pad_id,
                block_size=cfg.frontend_patch_size,
                step=step,
                max_steps=max_steps,
                return_mask=True,
                generator_seed=eval_seed + i,
                fixed_mask_ratios=(0.10, 0.22),
            )
        else:
            corrupted, targets, t, full_mask = make_diffusion_batch(
                clean_ids,
                mask_id=mask_id,
                pad_id=pad_id,
                boundary_ids=boundary_ids,
                step=step,
                max_steps=max_steps,
                return_mask=True,
                generator_seed=eval_seed + i,
                fixed_mask_ratios=(0.10, 0.22),
            )

        logits = model(corrupted, t)

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
        )

        pred = logits.argmax(dim=-1)
        mask = targets.ne(-100)

        total_correct += int((pred[mask] == clean_ids[mask]).sum().item())
        total_count += int(mask.sum().item())
        total_loss += float(loss.item())
        total_batches += 1

        if cfg.frontend_type == "block_word":
            block_metrics = compute_block_metrics_from_mask(
                clean_ids=clean_ids,
                pred_ids=pred,
                full_mask=full_mask,
                pad_id=pad_id,
                block_size=cfg.frontend_patch_size,
                logits=logits,
            )
            aux_metric_1_sum += block_metrics["exact_recovery_full_block"]
            aux_metric_2_sum += block_metrics["exact_recovery_mixed_block"]
            aux_metric_3_sum += block_metrics["mean_confidence_on_wrong"]
        else:
            span_metrics = compute_span_metrics_from_mask(
                clean_ids=clean_ids,
                pred_ids=pred,
                full_mask=full_mask,
                pad_id=pad_id,
                boundary_ids=boundary_ids,
            )
            aux_metric_1_sum += span_metrics["whole_word_recovery_rate"]
            aux_metric_2_sum += span_metrics["avg_span_recovery_ratio"]
            aux_metric_3_sum += 0.0
        aux_batches += 1

    return {
        "loss": total_loss / max(1, total_batches),
        "char_masked_acc": total_correct / max(1, total_count),
        "masked_nll": total_loss / max(1, total_batches),
        "aux_metric_1": aux_metric_1_sum / max(1, aux_batches),
        "aux_metric_2": aux_metric_2_sum / max(1, aux_batches),
        "aux_metric_3": aux_metric_3_sum / max(1, aux_batches),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    device = get_device()

    payload = torch.load(args.checkpoint, map_location=device)
    config = DiffusionConfig.from_dict(payload["config"])
    meta = payload["meta"]

    model = DiffusionTransformer(config).to(device)
    load_result = model.load_state_dict(remap_block_word_checkpoint_state(payload["model_state"]), strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        print(
            f"[checkpoint-load] missing={len(load_result.missing_keys)} "
            f"unexpected={len(load_result.unexpected_keys)}"
        )
    model.eval()

    step = int(payload.get("step", 0)) if args.step is None else args.step
    max_steps = step if args.max_steps is None else args.max_steps
    stride = max(1, config.max_seq_len // 2) if args.stride is None else args.stride

    val_ids = torch.load(args.data_dir / "val_ids.pt", map_location="cpu")
    ds = TokenSequenceDataset(
        token_ids=val_ids,
        seq_len=config.max_seq_len,
        stride=stride,
        boundary_ids=meta["boundary_ids"],
        snap_to_boundary=False,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=False,
        persistent_workers=(args.num_workers > 0),
    )

    metrics = evaluate(
        model=model,
        loader=loader,
        device=device,
        mask_id=meta["mask_id"],
        pad_id=meta["pad_id"],
        boundary_ids=meta["boundary_ids"],
        step=step,
        max_steps=max_steps,
        max_batches=args.max_eval_batches,
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
