from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from diffusion_data import make_block_denoise_batch, make_demo_diffusion_example
from generate import (
    encode_prompt_for_generation,
    get_device,
    iterative_generate,
    suppress_special_token_logits,
)
from model import DiffusionConfig, DiffusionTransformer, remap_block_word_checkpoint_state
from preprocess import CharTokenizer


def ensure_streamlit_runtime() -> None:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        from streamlit.web import cli as stcli
    except Exception:
        return

    if get_script_run_ctx() is not None:
        return

    passthrough_args = sys.argv[1:]
    if not any(arg.startswith("--server.address") for arg in passthrough_args):
        passthrough_args = ["--server.address=127.0.0.1", *passthrough_args]
    if not any(arg.startswith("--browser.gatherUsageStats") for arg in passthrough_args):
        passthrough_args = ["--browser.gatherUsageStats=false", *passthrough_args]

    sys.argv = ["streamlit", "run", os.path.abspath(__file__), *passthrough_args]
    raise SystemExit(stcli.main())


ensure_streamlit_runtime()

import streamlit as st

st.set_page_config(page_title="Char Diffusion Generator", layout="wide")


@st.cache_resource
def load_model(checkpoint_path: str):
    device = get_device()
    payload = torch.load(Path(checkpoint_path), map_location=device)

    config = DiffusionConfig.from_dict(payload["config"])
    meta = payload["meta"]
    tokenizer = CharTokenizer.load(Path(payload["tokenizer_path"]))

    model = DiffusionTransformer(config).to(device)
    load_result = model.load_state_dict(remap_block_word_checkpoint_state(payload["model_state"]), strict=False)
    model.eval()

    return model, tokenizer, config, meta, payload, device, load_result


def render_text_block(container, text: str, min_height: int = 180) -> None:
    escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    container.markdown(
        f"""
<div style="
    background-color: #262730;
    color: #fafafa;
    padding: 1rem;
    border-radius: 0.5rem;
    min-height: {min_height}px;
    white-space: pre-wrap;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.95rem;
    line-height: 1.4;
">{escaped}</div>
""",
        unsafe_allow_html=True,
    )


def safe_decode(tokenizer: CharTokenizer, ids: torch.Tensor) -> str:
    return tokenizer.decode(ids.tolist(), skip_special=True)


def visualize_whitespace(text: str) -> str:
    return text.replace(" ", "·").replace("\n", "↵\n")


def topk_diagnostics(
    model: DiffusionTransformer,
    tokenizer: CharTokenizer,
    meta: dict,
    prompt: str,
    total_len: int,
    device: torch.device,
    positions: int = 8,
    top_k: int = 8,
) -> list[dict]:
    model_len = model.config.seq_len
    visible_len = min(total_len, model_len)
    prompt_ids = encode_prompt_for_generation(tokenizer, prompt, visible_len)
    seq = torch.full((1, model_len), meta["pad_id"], dtype=torch.long, device=device)
    seq[:, :visible_len] = meta["mask_id"]
    if prompt_ids:
        seq[0, :len(prompt_ids)] = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    with torch.no_grad():
        logits = model(seq, torch.ones((1,), device=device))
        logits = suppress_special_token_logits(logits, meta)
        probs = torch.softmax(logits, dim=-1)

    rows: list[dict] = []
    for pos in range(len(prompt_ids), min(visible_len, len(prompt_ids) + positions)):
        values, indices = torch.topk(probs[0, pos], k=min(top_k, probs.size(-1)))
        row = {"position": pos, "top1_token": repr(tokenizer.id_to_token[int(indices[0].item())]), "top1_prob": float(values[0].item())}
        for rank, (value, index) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
            row[f"top{rank}"] = f"{repr(tokenizer.id_to_token[int(index)])} ({value:.4f})"
        rows.append(row)
    return rows


def compute_global_context_len(config: DiffusionConfig) -> int | None:
    if config.frontend_type != "block_word":
        return None
    return (config.max_seq_len + config.frontend_patch_size - 1) // config.frontend_patch_size


st.title("Character Diffusion Generator")
st.caption("Load a checkpoint, inspect corruption, then run iterative denoising.")

checkpoint = st.text_input(
    "Checkpoint",
    "checkpoints/run_clean_block_word/best.pt",
    key="checkpoint_input",
)

load_clicked = st.button("Load Checkpoint", key="load_checkpoint_button")

if "loaded_checkpoint" not in st.session_state:
    st.session_state.loaded_checkpoint = checkpoint

if load_clicked:
    st.session_state.loaded_checkpoint = checkpoint

try:
    model, tokenizer, config, meta, payload, device, load_result = load_model(st.session_state.loaded_checkpoint)
except Exception as exc:
    st.error(f"Failed to load checkpoint: {exc}")
    st.stop()

global_context_len = compute_global_context_len(config)

with st.expander("Model Summary", expanded=True):
    left, right = st.columns(2)
    with left:
        st.write(f"`device`: {device}")
        st.write(f"`frontend_type`: {config.frontend_type}")
        st.write(f"`max_seq_len`: {config.max_seq_len}")
        st.write(f"`d_model`: {config.d_model}")
        st.write(f"`n_layers`: {config.n_layers}")
        st.write(f"`n_heads`: {config.n_heads}")
        st.write(f"`local_radius`: {config.local_radius}")
        st.write(f"`global_stride`: {config.global_stride}")
        st.write(f"`global_sinks`: {config.global_sinks}")
        st.write(f"`local_neighbor_radius_blocks`: {config.local_neighbor_radius_blocks}")
    with right:
        st.write(f"`checkpoint_step`: {payload.get('step', 0)}")
        st.write(f"`vocab_size`: {config.vocab_size}")
        st.write(f"`xsa_mode`: {config.xsa_mode}")
        st.write(f"`use_attention_residuals`: {config.use_attention_residuals}")
        st.write(f"`load_missing_keys`: {len(load_result.missing_keys)}")
        st.write(f"`load_unexpected_keys`: {len(load_result.unexpected_keys)}")
        if global_context_len is not None:
            st.write(f"`frontend_patch_size`: {config.frontend_patch_size}")
            st.write(f"`global_context_vectors`: {global_context_len}")
            st.write(
                f"`mapping`: {config.max_seq_len} chars -> {global_context_len} global context vectors"
            )
        else:
            st.write(f"`global_context_window`: {config.max_seq_len} sparse token positions")
if config.frontend_type == "block_word":
    st.success(
        "Loaded clean 16-char block diffusion frontend with token-halo plus side-context local window."
    )
else:
    st.warning(f"Unsupported frontend type in this cleaned app: {config.frontend_type}")

preset = st.selectbox(
    "Quick prefix test",
    [
        "custom",
        "once upon a time ",
        "there was a ",
        "she said that ",
        "in the middle of ",
    ],
    index=1,
)

default_prompt = "" if preset == "custom" else preset
prompt = st.text_area("Prompt", default_prompt, height=120, key="prompt_input")

gen_col, preview_col = st.columns(2)

with gen_col:
    max_gen_len = min(2048, max(16, config.max_seq_len))
    gen_len = st.slider("Generation length", 16, max_gen_len, min(256, max_gen_len), 16, key="gen_len_slider")
    steps = st.slider("Denoising steps", 8, 256, 96, 8, key="steps_slider")
    generation_mode = st.selectbox(
        "Generation mode",
        ["denoise", "left_to_right"],
        index=1,
        key="generation_mode_select",
    )
    temperature = st.slider("Temperature", 0.3, 1.2, 0.60, 0.05, key="temp_slider")
    top_k = st.slider("Top-k", 1, 64, 16, 1, key="topk_slider")
    generation_chunk_size = st.slider("Left-to-right chunk size", 1, 32, 1, 1, key="generation_chunk_size_slider")
    callback_every = st.slider("UI update every N steps", 1, 16, 8, 1, key="callback_every_slider")
    pause_seconds = st.slider("Pause between updates (seconds)", 0.0, 0.5, 0.03, 0.01, key="pause_slider")

with preview_col:
    preview_text = st.text_area(
        "Diffusion Preview Text",
        prompt if prompt else "once upon a time there was a small house in the woods.",
        height=120,
        key="preview_input",
    )
    preview_seed = st.number_input("Preview seed", min_value=0, value=12345, step=1, key="preview_seed")
    preview_button = st.button("Preview Corruption", key="preview_button")
    diagnostic_mode = st.checkbox("Diagnostic mode", value=True, key="diagnostic_mode")
    diagnostic_positions = st.slider("Inspect generated positions", 4, 24, 8, 1, key="diagnostic_positions")
    diagnostic_topk = st.slider("Top-k per position", 3, 12, 8, 1, key="diagnostic_topk")

preview_clean_box = st.empty()
preview_corrupt_box = st.empty()

if preview_button:
    preview_ids = tokenizer.encode(preview_text, add_bos=False, add_eos=False)
    preview_ids = preview_ids[: config.max_seq_len]
    if not preview_ids:
        st.warning("Preview text is empty after tokenization.")
    else:
        clean_tensor = torch.tensor(preview_ids, dtype=torch.long)
        if config.frontend_type == "block_word":
            clean_batch = clean_tensor.unsqueeze(0)
            corrupted, _, t, full_mask = make_block_denoise_batch(
                clean_batch,
                mask_id=meta["mask_id"],
                pad_id=meta["pad_id"],
                block_size=config.frontend_patch_size,
                step=int(payload.get("step", 0)),
                max_steps=max(1, int(payload.get("step", 1))),
                return_mask=True,
                generator_seed=int(preview_seed),
            )
            preview = {
                "clean_ids": clean_batch[0],
                "corrupted_ids": corrupted[0],
                "mask": full_mask[0],
                "t": t[0],
            }
        else:
            preview = make_demo_diffusion_example(
                clean_tensor,
                mask_id=meta["mask_id"],
                pad_id=meta["pad_id"],
                boundary_ids=meta["boundary_ids"],
                step=int(payload.get("step", 0)),
                max_steps=max(1, int(payload.get("step", 1))),
                generator_seed=int(preview_seed),
            )
        st.markdown("### Diffusion Preview")
        render_text_block(preview_clean_box, safe_decode(tokenizer, preview["clean_ids"]), min_height=140)
        render_text_block(preview_corrupt_box, safe_decode(tokenizer, preview["corrupted_ids"]), min_height=140)
        st.caption(
            f"mask_ratio={(preview['mask'].float().mean().item() * 100):.1f}% | "
            f"t={float(preview['t'].item()):.3f}"
        )

status_box = st.empty()
progress_bar = st.progress(0.0)
step_info_box = st.empty()

st.markdown("### Live sampled text")
live_text_box = st.empty()

st.markdown("### Final output")
final_text_box = st.empty()
diagnostic_box = st.empty()

if st.button("Generate", key="generate_button"):
    prompt_len = len(encode_prompt_for_generation(tokenizer, prompt, config.max_seq_len))
    total_len = min(config.max_seq_len, prompt_len + gen_len)

    if total_len <= 0:
        st.warning("Prompt is empty.")
        st.stop()

    status_box.info(
        f"Generating on `{device}` | total_len={total_len} | "
        + f"global_context={((total_len + config.frontend_patch_size - 1) // config.frontend_patch_size)}"
    )
    progress_bar.progress(0.0)
    step_info_box.empty()
    render_text_block(live_text_box, "")
    render_text_block(final_text_box, "")

    def streamlit_callback(info: dict) -> None:
        progress_bar.progress(min(max(float(info["progress"]), 0.0), 1.0))
        step_info_box.markdown(
            f"**Step:** {info['step']}/{info['total_steps']}  \n"
            f"**Progress:** {info['progress']:.2%}"
        )
        render_text_block(live_text_box, info["sampled_text"])
        if info["final"]:
            render_text_block(final_text_box, info["sampled_text"])

    text = iterative_generate(
        model=model,
        tokenizer=tokenizer,
        meta=meta,
        prompt=prompt,
        total_len=total_len,
        steps=steps,
        temperature=temperature,
        top_k=top_k,
        device=device,
        generation_mode=generation_mode,
        generation_chunk_size=generation_chunk_size,
        step_callback=streamlit_callback,
        callback_every=callback_every,
        pause_seconds=pause_seconds,
    )

    progress_bar.progress(1.0)
    render_text_block(live_text_box, text)
    render_text_block(final_text_box, text)
    if diagnostic_mode:
        rows = topk_diagnostics(
            model=model,
            tokenizer=tokenizer,
            meta=meta,
            prompt=prompt,
            total_len=total_len,
            device=device,
            positions=diagnostic_positions,
            top_k=diagnostic_topk,
        )
        with diagnostic_box.container():
            st.markdown("### Diagnostics")
            st.write("Visible whitespace preview")
            render_text_block(st, visualize_whitespace(text), min_height=120)
            st.write("Raw Python repr")
            st.code(repr(text))
            st.write("Top-k on first generated positions from the initial masked suffix")
            st.dataframe(rows, width="stretch")
    status_box.success("Generation finished.")
