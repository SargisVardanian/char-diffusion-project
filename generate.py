from __future__ import annotations

import argparse
import math
import re
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from model import DiffusionConfig, DiffusionTransformer, remap_block_word_checkpoint_state
from preprocess import CharTokenizer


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


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0 or k >= logits.size(-1):
        return logits
    values, _ = torch.topk(logits, k, dim=-1)
    threshold = values[..., -1, None]
    return torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)


def suppress_special_token_logits(logits: torch.Tensor, meta: dict) -> torch.Tensor:
    special_ids = {
        meta.get("pad_id"),
        meta.get("mask_id"),
        meta.get("bos_id"),
        meta.get("eos_id"),
        meta.get("unk_id"),
    }
    vocab_size = logits.size(-1)
    for token_id in special_ids:
        if token_id is None:
            continue
        token_id = int(token_id)
        if 0 <= token_id < vocab_size:
            logits[..., token_id] = float("-inf")
    return logits


def clean_display_text(text: str) -> str:
    text = re.sub(r"[ ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def encode_prompt_for_generation(tokenizer: CharTokenizer, prompt: str, max_len: int) -> list[int]:
    prompt_ids = tokenizer.encode(prompt, add_bos=False, add_eos=False)
    if prompt and prompt[-1].isspace():
        if prompt[-1] == "\n":
            trailing_token = "\n"
        else:
            trailing_token = " "
        trailing_id = tokenizer.token_to_id.get(trailing_token)
        if trailing_id is not None and (not prompt_ids or prompt_ids[-1] != trailing_id):
            prompt_ids.append(trailing_id)
    return prompt_ids[:max_len]


@torch.no_grad()
def left_to_right_generate(
    model: DiffusionTransformer,
    tokenizer: CharTokenizer,
    meta: dict,
    prompt: str,
    total_len: int,
    temperature: float,
    top_k: int,
    device: torch.device,
    step_callback: Callable[[dict], None] | None = None,
    callback_every: int = 8,
    pause_seconds: float = 0.0,
    chunk_size: int = 1,
) -> str:
    model_cfg = get_model_config(model)
    model_len = model_cfg.seq_len
    visible_len = min(total_len, model_len)
    prompt_ids = encode_prompt_for_generation(tokenizer, prompt, visible_len)
    prompt_len = len(prompt_ids)
    mask_id = meta["mask_id"]
    pad_id = meta["pad_id"]

    seq = torch.full((1, model_len), pad_id, dtype=torch.long, device=device)
    if prompt_ids:
        seq[0, :prompt_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    chunk_size = max(1, int(chunk_size))
    total_steps = max(1, math.ceil((visible_len - prompt_len) / chunk_size))
    step_idx = 0
    for pos in range(prompt_len, visible_len, chunk_size):
        chunk_end = min(visible_len, pos + chunk_size)
        seq[:, pos:visible_len] = mask_id
        seq[:, visible_len:] = pad_id
        t = torch.full((1,), 0.25, device=device)
        logits = model(seq, t) / max(temperature, 1e-5)
        logits = suppress_special_token_logits(logits, meta)
        logits = top_k_filter(logits, top_k)
        probs = F.softmax(logits[:, pos:chunk_end, :], dim=-1)
        next_ids = torch.multinomial(probs.reshape(-1, probs.size(-1)), num_samples=1).reshape(-1)
        seq[0, pos:chunk_end] = next_ids

        step_idx += 1
        generated = chunk_end - prompt_len
        should_callback = (
            step_callback is not None
            and (step_idx == 1 or step_idx % callback_every == 0 or chunk_end == visible_len)
        )
        if should_callback:
            sampled_text = clean_display_text(tokenizer.decode(seq[0, :chunk_end].tolist(), skip_special=True))
            step_callback(
                {
                    "step": step_idx,
                    "total_steps": total_steps,
                    "progress": generated / float(max(1, visible_len - prompt_len)),
                    "sampled_text": sampled_text,
                    "final": False,
                }
            )
            if pause_seconds > 0:
                time.sleep(pause_seconds)

    final_text = clean_display_text(tokenizer.decode(seq[0, :visible_len].tolist(), skip_special=True))
    if step_callback is not None:
        step_callback(
            {
                "step": total_steps,
                "total_steps": total_steps,
                "progress": 1.0,
                "sampled_text": final_text,
                "final": True,
            }
        )
    return final_text


@torch.no_grad()
def iterative_block_generate(
    model: DiffusionTransformer,
    tokenizer: CharTokenizer,
    meta: dict,
    prompt: str,
    total_len: int,
    steps: int,
    temperature: float,
    top_k: int,
    device: torch.device,
    step_callback: Callable[[dict], None] | None = None,
    callback_every: int = 8,
    pause_seconds: float = 0.0,
) -> str:
    model_cfg = get_model_config(model)
    model_len = model_cfg.seq_len
    visible_len = min(total_len, model_len)
    prompt_ids = encode_prompt_for_generation(tokenizer, prompt, visible_len)
    mask_id = meta["mask_id"]
    pad_id = meta["pad_id"]
    block_size = model_cfg.frontend_patch_size

    seq = torch.full((1, model_len), pad_id, dtype=torch.long, device=device)
    seq[:, :visible_len] = mask_id
    fixed = torch.zeros((1, model_len), dtype=torch.bool, device=device)
    fixed[:, visible_len:] = True

    prompt_len = len(prompt_ids)
    if prompt_ids:
        seq[0, :prompt_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        fixed[0, :prompt_len] = True

    if prompt_len >= visible_len:
        final_text = clean_display_text(tokenizer.decode(seq[0, :visible_len].tolist(), skip_special=True))
        if step_callback is not None:
            step_callback(
                {
                    "step": 0,
                    "total_steps": 0,
                    "progress": 1.0,
                    "sampled_text": final_text,
                    "final": True,
                }
            )
        return final_text

    suffix_len = visible_len - prompt_len
    suffix_positions = torch.arange(prompt_len, visible_len, device=device)

    for step_idx in range(steps):
        progress = (step_idx + 1) / max(1, steps)
        t_value = 1.0 - step_idx / max(1, steps - 1)
        t = torch.full((1,), t_value, device=device)

        logits = model(seq, t) / max(temperature, 1e-5)
        logits = suppress_special_token_logits(logits, meta)
        logits = top_k_filter(logits, top_k)
        probs = F.softmax(logits, dim=-1)

        mutable = ~fixed
        if bool(mutable.any().item()):
            sampled = torch.multinomial(probs[mutable], num_samples=1).squeeze(-1)
            proposal = seq.clone()
            proposal[mutable] = sampled
        else:
            proposal = seq

        conf = probs.gather(-1, proposal.unsqueeze(-1)).squeeze(-1)
        suffix_conf = conf[0, prompt_len:visible_len]

        target_fixed_suffix = min(
            suffix_len,
            max(1, int(round(suffix_len * (1.0 - math.cos(progress * math.pi / 2.0))))),
        )
        keep_rel = torch.topk(suffix_conf, k=target_fixed_suffix).indices

        next_seq = seq.clone()
        next_seq[0, prompt_len:visible_len] = mask_id
        next_seq[0, prompt_len + keep_rel] = proposal[0, prompt_len + keep_rel]
        if prompt_ids:
            next_seq[0, :prompt_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        next_seq[:, visible_len:] = pad_id
        seq = next_seq

        fixed = torch.zeros((1, model_len), dtype=torch.bool, device=device)
        fixed[:, visible_len:] = True
        if prompt_ids:
            fixed[0, :prompt_len] = True
        fixed[0, prompt_len + keep_rel] = True

        sampled_text = clean_display_text(tokenizer.decode(seq[0, :visible_len].tolist(), skip_special=True))
        should_callback = (
            step_callback is not None
            and (step_idx == 0 or (step_idx + 1) % callback_every == 0 or step_idx == steps - 1)
        )
        if should_callback:
            step_callback(
                {
                    "step": step_idx + 1,
                    "total_steps": steps,
                    "progress": float(fixed[0, :visible_len].sum().item()) / float(max(1, visible_len)),
                    "sampled_text": sampled_text[:visible_len],
                    "final": False,
                }
            )
            if pause_seconds > 0:
                time.sleep(pause_seconds)

    final_text = clean_display_text(tokenizer.decode(seq[0, :visible_len].tolist(), skip_special=True))
    if step_callback is not None:
        step_callback(
                {
                    "step": steps,
                    "total_steps": steps,
                    "progress": 1.0,
                    "sampled_text": final_text,
                "final": True,
            }
        )
    return final_text


@torch.no_grad()
def iterative_generate(
    model: DiffusionTransformer,
    tokenizer: CharTokenizer,
    meta: dict,
    prompt: str,
    total_len: int,
    steps: int,
    temperature: float,
    top_k: int,
    device: torch.device,
    generation_mode: str = "left_to_right",
    generation_chunk_size: int = 1,
    step_callback: Callable[[dict], None] | None = None,
    callback_every: int = 8,
    pause_seconds: float = 0.0,
) -> str:
    model_cfg = get_model_config(model)
    if generation_mode == "left_to_right":
        return left_to_right_generate(
            model=model,
            tokenizer=tokenizer,
            meta=meta,
            prompt=prompt,
            total_len=total_len,
            temperature=temperature,
            top_k=top_k,
            device=device,
            step_callback=step_callback,
            callback_every=callback_every,
            pause_seconds=pause_seconds,
            chunk_size=generation_chunk_size,
        )

    if model_cfg.frontend_type == "block_word":
        return iterative_block_generate(
            model=model,
            tokenizer=tokenizer,
            meta=meta,
            prompt=prompt,
            total_len=total_len,
            steps=steps,
            temperature=temperature,
            top_k=top_k,
            device=device,
            step_callback=step_callback,
            callback_every=callback_every,
            pause_seconds=pause_seconds,
        )

    model_len = model_cfg.seq_len
    visible_len = min(total_len, model_len)
    prompt_ids = encode_prompt_for_generation(tokenizer, prompt, visible_len)

    seq = torch.full((1, model_len), meta["pad_id"], dtype=torch.long, device=device)
    seq[:, :visible_len] = meta["mask_id"]
    fixed = torch.zeros((1, model_len), dtype=torch.bool, device=device)
    if visible_len < model_len:
        fixed[:, visible_len:] = True

    if prompt_ids:
        seq[0, :len(prompt_ids)] = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        fixed[0, :len(prompt_ids)] = True

    boundary_ids = set(meta.get("boundary_ids", []))

    for step_idx in range(steps):
        t_value = 1.0 - step_idx / max(1, steps - 1)
        t = torch.full((1,), t_value, device=device)

        logits = model(seq, t)
        logits = logits / max(temperature, 1e-5)
        logits = suppress_special_token_logits(logits, meta)
        logits = top_k_filter(logits, top_k)
        probs = F.softmax(logits, dim=-1)

        masked = ~fixed
        if not masked[:, :visible_len].any():
            break

        sampled = torch.multinomial(probs[masked], num_samples=1).squeeze(-1)
        seq[masked] = sampled

        conf = probs.gather(-1, seq.unsqueeze(-1)).squeeze(-1)
        conf[fixed] = -1.0

        progress = (step_idx + 1) / max(1, steps)
        if progress < 0.70:
            boundary_penalty = 0.20
            for bid in boundary_ids:
                conf[seq == bid] -= boundary_penalty

        remaining = int((~fixed[:, :visible_len]).sum().item())
        reveal_fraction = 1.0 - math.cos(progress * math.pi / 2.0)
        target_fixed = len(prompt_ids) + int(round((visible_len - len(prompt_ids)) * reveal_fraction))
        current_fixed = int(fixed[:, :visible_len].sum().item())
        reveal = max(0, min(visible_len - current_fixed, target_fixed - current_fixed))

        if reveal > 0:
            top_positions = torch.topk(conf[0], k=min(reveal, remaining)).indices
            fixed[0, top_positions] = True

        unresolved = ~fixed
        seq[unresolved] = meta["mask_id"]

        sampled_text = clean_display_text(tokenizer.decode(seq[0, :visible_len].tolist(), skip_special=True))

        should_callback = (
            step_callback is not None
            and (step_idx == 0 or (step_idx + 1) % callback_every == 0 or step_idx == steps - 1)
        )

        if should_callback:
            step_callback(
                {
                    "step": step_idx + 1,
                    "total_steps": steps,
                    "progress": float(fixed[:, :visible_len].sum().item()) / float(max(1, visible_len)),
                    "sampled_text": sampled_text,
                    "final": False,
                }
            )
            if pause_seconds > 0:
                time.sleep(pause_seconds)

    unresolved = ~fixed[:, :visible_len]
    if bool(unresolved.any().item()):
        t = torch.zeros((1,), device=device)
        logits = model(seq, t)
        logits = suppress_special_token_logits(logits, meta)
        visible_seq = seq[:, :visible_len]
        visible_seq[unresolved] = logits[:, :visible_len].argmax(dim=-1)[unresolved]
        seq[:, :visible_len] = visible_seq

    final_text = clean_display_text(tokenizer.decode(seq[0, :visible_len].tolist(), skip_special=True))

    if step_callback is not None:
        step_callback(
            {
                "step": steps,
                "total_steps": steps,
                "progress": 1.0,
                "sampled_text": final_text,
                "final": True,
            }
        )

    return final_text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/run_clean_block_word/best.pt"))
    parser.add_argument("--prompt", type=str, default="once upon a time ")
    parser.add_argument("--gen_len", type=int, default=48)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.60)
    parser.add_argument("--top_k", type=int, default=16)
    parser.add_argument("--generation_mode", type=str, default="left_to_right", choices=["denoise", "left_to_right"])
    parser.add_argument(
        "--generation_chunk_size",
        type=int,
        default=1,
        help="Use 1 for strict left-to-right quality checks. Larger chunks do not condition within the chunk.",
    )
    parser.add_argument("--callback_every", type=int, default=8)
    parser.add_argument("--pause_seconds", type=float, default=0.0)
    args = parser.parse_args()

    device = get_device()
    payload = torch.load(args.checkpoint, map_location=device)

    config = DiffusionConfig.from_dict(payload["config"])
    meta = payload["meta"]
    tokenizer = CharTokenizer.load(Path(payload["tokenizer_path"]))

    model = DiffusionTransformer(config).to(device)
    load_result = model.load_state_dict(remap_block_word_checkpoint_state(payload["model_state"]), strict=False)
    model.eval()
    if load_result.missing_keys or load_result.unexpected_keys:
        print(
            f"[checkpoint-load] missing={len(load_result.missing_keys)} "
            f"unexpected={len(load_result.unexpected_keys)}"
        )

    prompt_len = len(encode_prompt_for_generation(tokenizer, args.prompt, config.max_seq_len))
    total_len = min(config.max_seq_len, prompt_len + args.gen_len)

    text = iterative_generate(
        model=model,
        tokenizer=tokenizer,
        meta=meta,
        prompt=args.prompt,
        total_len=total_len,
        steps=args.steps,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
        generation_mode=args.generation_mode,
        generation_chunk_size=args.generation_chunk_size,
        step_callback=None,
        callback_every=args.callback_every,
        pause_seconds=args.pause_seconds,
    )
    print(text)


if __name__ == "__main__":
    main()
