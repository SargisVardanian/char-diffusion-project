from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from diffusion_data import (
    TokenSequenceDataset,
    compute_span_metrics_from_mask,
    make_diffusion_batch,
    make_prefix_next_span_batch,
)
from model import DiffusionConfig, DiffusionTransformer


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
):
    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))

        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)

        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(
    model: DiffusionTransformer,
    loader: DataLoader,
    device: torch.device,
    mask_id: int,
    pad_id: int,
    boundary_ids: list[int],
    prefix_tail_len: int,
    prefix_min_context_len: int,
    prefix_max_context_len: int | None,
    step: int,
    max_steps: int,
    max_batches: int = 50,
    eval_seed: int = 12345,
):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    total_batches = 0
    prefix_loss = 0.0
    prefix_batches = 0

    ww_sum = 0.0
    span_sum = 0.0
    span_batches = 0

    for i, clean_ids in enumerate(loader):
        if i >= max_batches:
            break

        clean_ids = clean_ids.to(device, non_blocking=False)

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

        span_metrics = compute_span_metrics_from_mask(
            clean_ids=clean_ids,
            pred_ids=pred,
            full_mask=full_mask,
            pad_id=pad_id,
            boundary_ids=boundary_ids,
        )
        ww_sum += span_metrics["whole_word_recovery_rate"]
        span_sum += span_metrics["avg_span_recovery_ratio"]
        span_batches += 1

        prefix_corrupted, prefix_targets, prefix_t = make_prefix_next_span_batch(
            clean_ids,
            mask_id=mask_id,
            pad_id=pad_id,
            span_len=prefix_tail_len,
            min_context_len=prefix_min_context_len,
            max_context_len=prefix_max_context_len,
            generator_seed=eval_seed + 100_000 + i,
        )
        prefix_logits = model(prefix_corrupted, prefix_t)
        prefix_loss += float(
            F.cross_entropy(
                prefix_logits.reshape(-1, prefix_logits.size(-1)),
                prefix_targets.reshape(-1),
                ignore_index=-100,
            ).item()
        )
        prefix_batches += 1

    model.train()

    return {
        "val_loss": total_loss / max(1, total_batches),
        "prefix_val_loss": prefix_loss / max(1, prefix_batches),
        "char_masked_acc": total_correct / max(1, total_count),
        "whole_word_recovery_rate": ww_sum / max(1, span_batches),
        "avg_span_recovery_ratio": span_sum / max(1, span_batches),
    }


def build_train_loader_for_shard(
    shard_path: Path,
    seq_len: int,
    stride: int,
    batch_size: int,
    boundary_ids: list[int],
    num_workers: int,
) -> DataLoader:
    shard_ids = torch.load(shard_path, map_location="cpu")
    ds = TokenSequenceDataset(
        token_ids=shard_ids,
        seq_len=seq_len,
        stride=stride,
        boundary_ids=boundary_ids,
        snap_to_boundary=True,
        snap_window=64,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=(num_workers > 0),
    )


def build_val_loader(
    val_ids: torch.Tensor,
    seq_len: int,
    stride: int,
    batch_size: int,
    boundary_ids: list[int],
    num_workers: int,
) -> DataLoader:
    ds = TokenSequenceDataset(
        token_ids=val_ids,
        seq_len=seq_len,
        stride=stride,
        boundary_ids=boundary_ids,
        snap_to_boundary=False,
        snap_window=64,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=(num_workers > 0),
    )


def save_checkpoint(
    path: Path,
    model: DiffusionTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler,
    step: int,
    epoch: int,
    next_shard_index: int,
    best_val: float,
    config: DiffusionConfig,
    meta: dict,
    tokenizer_path: Path,
    best_metric_name: str = "val_loss",
    best_metric_value: float | None = None,
):
    ckpt = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "step": step,
        "epoch": epoch,
        "next_shard_index": next_shard_index,
        "best_val": best_val,
        "best_metric_name": best_metric_name,
        "best_metric_value": best_val if best_metric_value is None else best_metric_value,
        "config": asdict(config),
        "meta": meta,
        "tokenizer_path": str(tokenizer_path),
    }
    torch.save(ckpt, path)


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--save_dir", type=Path, required=True)

    parser.add_argument("--seq_len", type=int, default=4096)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=4)

    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.05)

    parser.add_argument("--max_steps", type=int, default=30000)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--steps_per_epoch", type=int, default=200)
    parser.add_argument("--eval_every_epoch", type=int, default=1)
    parser.add_argument("--log_every", type=int, default=20)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=300)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)

    parser.add_argument("--resume_from", type=Path, default=None)
    parser.add_argument("--init_from", type=Path, default=None)
    parser.add_argument("--restore_optimizer_state", action="store_true")
    parser.add_argument("--restore_scheduler_state", action="store_true")

    parser.add_argument(
        "--objective_mode",
        type=str,
        default="mixed",
        choices=["mixed", "denoise", "prefix"],
        help="Training objective selector. mixed uses --denoise_prob; denoise/prefix force one stage.",
    )
    parser.add_argument("--denoise_prob", type=float, default=0.75)
    parser.add_argument(
        "--prefix_tail_len",
        type=int,
        default=1,
        help="Length of the next span to predict for the prefix continuation objective.",
    )
    parser.add_argument(
        "--prefix_min_context_len",
        type=int,
        default=128,
        help="Minimum visible prefix length before the next predicted span.",
    )
    parser.add_argument(
        "--prefix_max_context_len",
        type=int,
        default=256,
        help="Maximum visible prefix length before the next predicted span.",
    )
    parser.add_argument(
        "--best_metric",
        type=str,
        default="auto",
        choices=["auto", "val_loss", "prefix_val_loss"],
        help="Metric used to save best.pt. auto uses prefix_val_loss when denoise_prob is 0, otherwise val_loss.",
    )
    parser.add_argument(
        "--overfit_prefix_batch_steps",
        type=int,
        default=0,
        help="Debug mode: overfit one fixed batch on the prefix objective for N optimizer steps, then exit.",
    )
    parser.add_argument(
        "--overfit_prefix_bug_threshold",
        type=float,
        default=1.0,
        help="Report a training bug if fixed-batch prefix loss stays above this value after overfit debug mode.",
    )

    parser.add_argument("--frontend_type", type=str, default="block_word", choices=["block_word"])
    parser.add_argument("--block_size", type=int, default=16)
    parser.add_argument("--local_radius", type=int, default=8)
    parser.add_argument("--global_stride", type=int, default=16)
    parser.add_argument("--global_sinks", type=int, default=4)
    parser.add_argument("--local_neighbor_radius_blocks", type=int, default=1)
    parser.add_argument("--use_xsa", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_attention_residuals", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)

    device = get_device()
    args.save_dir.mkdir(parents=True, exist_ok=True)
    metrics_log_path = args.save_dir / "train_log.jsonl"
    print(
        f"[run] frontend=block_word seq_len={args.seq_len} "
        f"d_model={args.d_model} layers={args.n_layers} xsa={args.use_xsa} "
        f"attn_residuals={args.use_attention_residuals} "
        f"neighbor_radius_blocks={args.local_neighbor_radius_blocks} "
        f"global_sinks={args.global_sinks} "
        f"objective_mode={args.objective_mode} denoise_prob={args.denoise_prob}"
    )

    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))
    tokenizer_path = args.data_dir / "tokenizer.json"

    if "boundary_ids" not in meta:
        raise ValueError("meta.json does not contain 'boundary_ids'. Re-run preprocess.py.")

    train_shards_dir = args.data_dir / "train_shards"
    shard_paths = sorted(train_shards_dir.glob("train_shard_*.pt"))
    if not shard_paths:
        raise ValueError(f"No train shards found in {train_shards_dir}. Re-run preprocess.py.")

    val_ids = torch.load(args.data_dir / "val_ids.pt", map_location="cpu")
    val_loader = build_val_loader(
        val_ids=val_ids,
        seq_len=args.seq_len,
        stride=args.stride,
        batch_size=args.batch_size,
        boundary_ids=meta["boundary_ids"],
        num_workers=args.num_workers,
    )

    config = DiffusionConfig(
        vocab_size=meta["vocab_size"],
        max_seq_len=args.seq_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        frontend_type="block_word",
        block_size=args.block_size,
        local_radius=args.local_radius,
        global_stride=args.global_stride,
        global_sinks=args.global_sinks,
        local_neighbor_radius_blocks=args.local_neighbor_radius_blocks,
        use_xsa=args.use_xsa,
        use_attention_residuals=args.use_attention_residuals,
    )
    model = DiffusionTransformer(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.99),
        weight_decay=0.01,
    )
    scheduler = build_scheduler(
        optimizer,
        warmup_steps=args.warmup_steps,
        total_steps=args.max_steps,
        min_lr_ratio=args.min_lr_ratio,
    )

    best_val = float("inf")
    effective_prefix_only = args.objective_mode == "prefix" or (
        args.objective_mode == "mixed" and args.denoise_prob <= 0.0
    )
    best_metric_name = "prefix_val_loss" if args.best_metric == "auto" and effective_prefix_only else args.best_metric
    if best_metric_name == "auto":
        best_metric_name = "val_loss"
    step = 0
    start_epoch = 0
    next_shard_index = 0

    if args.resume_from is not None and args.resume_from.exists():
        payload = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(payload["model_state"])

        if args.restore_optimizer_state and "optimizer_state" in payload:
            optimizer.load_state_dict(payload["optimizer_state"])

        if args.restore_scheduler_state and "scheduler_state" in payload:
            scheduler.load_state_dict(payload["scheduler_state"])

        step = int(payload.get("step", 0))
        start_epoch = int(payload.get("epoch", 0))
        payload_best_metric_name = str(payload.get("best_metric_name", "val_loss"))
        if payload_best_metric_name == best_metric_name:
            best_val = float(payload.get("best_metric_value", payload.get("best_val", float("inf"))))
        else:
            best_val = float("inf")

        if "next_shard_index" in payload:
            next_shard_index = int(payload["next_shard_index"]) % len(shard_paths)
        else:
            prev_shard = int(payload.get("shard_index", 0))
            next_shard_index = (prev_shard + 1) % len(shard_paths)

        print(
            f"Resumed from {args.resume_from} | "
            f"step={step} epoch={start_epoch} next_shard={next_shard_index}"
        )
    elif args.init_from is not None and args.init_from.exists():
        payload = torch.load(args.init_from, map_location=device)
        missing, unexpected = model.load_state_dict(payload["model_state"], strict=False)
        print(
            f"Initialized from {args.init_from} | "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        )
        if missing:
            print(f"[init_from] missing sample: {list(missing)[:8]}")
        if unexpected:
            print(f"[init_from] unexpected sample: {list(unexpected)[:8]}")
        best_val = float("inf")

    if step >= args.max_steps:
        print("max_steps already reached. Exiting without starting a new epoch.")
        return

    optimizer.zero_grad(set_to_none=True)
    shard_count = len(shard_paths)
    current_shard_index = next_shard_index

    if args.overfit_prefix_batch_steps > 0:
        train_loader = build_train_loader_for_shard(
            shard_path=shard_paths[current_shard_index],
            seq_len=args.seq_len,
            stride=args.stride,
            batch_size=args.batch_size,
            boundary_ids=meta["boundary_ids"],
            num_workers=0,
        )
        fixed_batch = next(iter(train_loader)).to(device, non_blocking=False)
        model.train()
        final_overfit_loss = float("inf")
        for overfit_step in range(1, args.overfit_prefix_batch_steps + 1):
            corrupted, targets, t = make_prefix_next_span_batch(
                fixed_batch,
                mask_id=meta["mask_id"],
                pad_id=meta["pad_id"],
                span_len=args.prefix_tail_len,
                min_context_len=args.prefix_min_context_len,
                max_context_len=args.prefix_max_context_len,
                generator_seed=12345,
            )
            logits = model(corrupted, t)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            final_overfit_loss = float(loss.item())
            if overfit_step == 1 or overfit_step % max(1, args.log_every) == 0:
                print(f"[overfit_prefix] step={overfit_step}/{args.overfit_prefix_batch_steps} loss={loss.item():.4f}")
        if final_overfit_loss > args.overfit_prefix_bug_threshold:
            print(
                "[overfit_prefix] TRAINING BUG SUSPECTED: "
                f"fixed-batch loss={final_overfit_loss:.4f} "
                f"> threshold={args.overfit_prefix_bug_threshold:.4f}. "
                "Check labels, mask alignment, optimizer, and model forward path."
            )
        else:
            print(
                "[overfit_prefix] fixed-batch check passed: "
                f"loss={final_overfit_loss:.4f} "
                f"<= threshold={args.overfit_prefix_bug_threshold:.4f}"
            )
        return

    for epoch in range(start_epoch, args.epochs):
        if step >= args.max_steps:
            break

        shard_path = shard_paths[current_shard_index]
        print(
            f"\n[epoch {epoch + 1}/{args.epochs}] "
            f"shard {current_shard_index + 1}/{shard_count}: {shard_path.name}"
        )

        train_loader = build_train_loader_for_shard(
            shard_path=shard_path,
            seq_len=args.seq_len,
            stride=args.stride,
            batch_size=args.batch_size,
            boundary_ids=meta["boundary_ids"],
            num_workers=args.num_workers,
        )

        micro = 0
        epoch_updates = 0
        last_objective_name = "denoise"

        for clean_ids in train_loader:
            if step >= args.max_steps:
                break
            if epoch_updates >= args.steps_per_epoch:
                break

            clean_ids = clean_ids.to(device, non_blocking=False)

            if args.objective_mode == "denoise":
                use_denoise = True
            elif args.objective_mode == "prefix":
                use_denoise = False
            else:
                use_denoise = random.random() < args.denoise_prob

            if use_denoise:
                objective_name = "denoise"
                corrupted, targets, t = make_diffusion_batch(
                    clean_ids,
                    mask_id=meta["mask_id"],
                    pad_id=meta["pad_id"],
                    boundary_ids=meta["boundary_ids"],
                    step=step,
                    max_steps=args.max_steps,
                )
            else:
                objective_name = "prefix"
                corrupted, targets, t = make_prefix_next_span_batch(
                    clean_ids,
                    mask_id=meta["mask_id"],
                    pad_id=meta["pad_id"],
                    span_len=args.prefix_tail_len,
                    min_context_len=args.prefix_min_context_len,
                    max_context_len=args.prefix_max_context_len,
                )

            logits = model(corrupted, t)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

            (loss / args.grad_accum_steps).backward()
            micro += 1
            last_objective_name = objective_name

            if micro % args.grad_accum_steps != 0:
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            step += 1
            epoch_updates += 1

            if step % args.log_every == 0 or step == 1:
                train_event = {
                    "event": "train",
                    "step": step,
                    "epoch": epoch + 1,
                    "epoch_step": epoch_updates,
                    "steps_per_epoch": args.steps_per_epoch,
                    "objective_mode": args.objective_mode,
                    "denoise_prob": float(args.denoise_prob),
                    "objective": last_objective_name,
                    "loss": float(loss.item()),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                }
                print(
                    f"step={step} "
                    f"epoch={epoch + 1} "
                    f"epoch_step={epoch_updates}/{args.steps_per_epoch} "
                    f"mode={args.objective_mode} "
                    f"obj={last_objective_name} "
                    f"loss={loss.item():.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}"
                )
                append_jsonl(metrics_log_path, train_event)

        next_epoch_shard_index = (current_shard_index + 1) % shard_count

        if (epoch + 1) % args.eval_every_epoch == 0:
            metrics = evaluate(
                model=model,
                loader=val_loader,
                device=device,
                mask_id=meta["mask_id"],
                pad_id=meta["pad_id"],
                boundary_ids=meta["boundary_ids"],
                prefix_tail_len=args.prefix_tail_len,
                prefix_min_context_len=args.prefix_min_context_len,
                prefix_max_context_len=args.prefix_max_context_len,
                step=step,
                max_steps=args.max_steps,
            )

            print(
                f"[eval] epoch={epoch + 1} "
                f"step={step} "
                f"main_metric=prefix_val_loss:{metrics['prefix_val_loss']:.4f} "
                f"val_loss={metrics['val_loss']:.4f} "
                f"prefix_val_loss={metrics['prefix_val_loss']:.4f} "
                f"char_masked_acc={metrics['char_masked_acc']:.4f} "
                f"whole_word_recovery_rate={metrics['whole_word_recovery_rate']:.4f} "
                f"avg_span_recovery_ratio={metrics['avg_span_recovery_ratio']:.4f}"
            )
            append_jsonl(
                metrics_log_path,
                {
                    "event": "eval",
                    "step": step,
                    "epoch": epoch + 1,
                    **{key: float(value) for key, value in metrics.items()},
                },
            )

            save_checkpoint(
                args.save_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                epoch=epoch + 1,
                next_shard_index=next_epoch_shard_index,
                best_val=best_val,
                config=config,
                meta=meta,
                tokenizer_path=tokenizer_path,
                best_metric_name=best_metric_name,
                best_metric_value=best_val,
            )

            metric_for_best = float(metrics[best_metric_name])
            if metric_for_best < best_val:
                best_val = metric_for_best
                save_checkpoint(
                    args.save_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    epoch=epoch + 1,
                    next_shard_index=next_epoch_shard_index,
                    best_val=best_val,
                    config=config,
                    meta=meta,
                    tokenizer_path=tokenizer_path,
                    best_metric_name=best_metric_name,
                    best_metric_value=best_val,
                )
                print(f"Saved best checkpoint by {best_metric_name}: {args.save_dir / 'best.pt'}")

        current_shard_index = next_epoch_shard_index


if __name__ == "__main__":
    main()
