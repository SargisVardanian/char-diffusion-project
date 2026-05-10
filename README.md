# Character-Level Masked Diffusion Language Model

A compact masked discrete diffusion model for symbolic text generation.

## Current Baseline Snapshot

Before the new experiment, the existing working code and weights were copied to:

```bash
backups/2026-04-12_xsa_frontend_baseline/
```

That snapshot includes the current `run_char/best.pt` and `run_char/last.pt`.

## What this project includes

- `download_data.py` — downloads Tiny Shakespeare or TinyStories presets.
- `preprocess.py` — builds a hybrid tokenizer (characters + optional digraphs/trigraphs), tokenizes text, and creates train/val splits plus diffusion-ready windows.
- `model.py` — clean block-word character diffusion transformer with token-halo plus side-context local windows, XSA in global attention, AttentionResidual history mixing, and a fixed sparse global mask over block summaries.
- `train.py` — training + validation + checkpointing with JSONL logs.
- `evaluate.py` — validation metrics from a saved checkpoint.
- `generate.py` — prompt-conditioned iterative denoising generation with step-by-step token reveal output.
- `download_checkpoint.py` — download a pretrained checkpoint from a direct URL.
- `app.py` — separate Streamlit app for visual generation and step-by-step inspection.

## Dataset choices

Start with `Tiny Shakespeare` for a fast local smoke test. Then move to:

- `TinyStories` for cleaner short-form English stories.
- `TinyStories-valid` or a small sampled subset when you want quicker iterations.
- your own plain-text corpus after the pipeline is stable.

The tokenizer already supports:

- single characters
- digits
- punctuation
- common digraphs/trigraphs like `th`, `sh`, `ch`, `ing`

## Recommended setup on a MacBook

Start with:

- `seq_len=512` or `1024`
- `d_model=384`
- `n_layers=6`
- `n_heads=6`
- `batch_size=4` (or `1-2` for longer context)
- `grad_accum_steps=8`

The main path now targets `max_seq_len=4096` with sparse attention instead of dense full attention.

Recommended starting point for your MacBook:

- `seq_len=4096`
- `d_model=384`
- `n_layers=6`
- `n_heads=6`
- `batch_size=2-4`
- `grad_accum_steps=4-8`

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Download data

```bash
python download_data.py --dataset tinyshakespeare --write-manifest
python download_data.py --dataset tinystories
```

## Build tokenizer and splits

```bash
python preprocess.py \
  --input data/tinyshakespeare/input.txt \
  --output_dir data/processed \
  --min_freq 2 \
  --max_extra_ngrams 48 \
  --seq_len 512 \
  --stride 256
```

## Train

```bash
python train.py \
  --data_dir data/processed \
  --save_dir checkpoints/run1 \
  --seq_len 512 \
  --batch_size 4 \
  --grad_accum_steps 8 \
  --d_model 384 \
  --n_layers 6 \
  --n_heads 6 \
  --max_steps 5000 \
  --eval_every 250 \
  --lr 3e-4 \
  --log_every 10
```

If `checkpoints/run1/best.pt` or `checkpoints/run1/last.pt` already exists, you can resume automatically:

```bash
python train.py \
  --data_dir data/processed \
  --save_dir checkpoints/run1 \
  --auto_resume
```

If you have a pretrained checkpoint URL, download it first:

```bash
python download_checkpoint.py \
  --url "https://example.com/best.pt" \
  --output checkpoints/pretrained/best.pt
```

Then continue training from it:

```bash
python train.py \
  --data_dir data/processed \
  --save_dir checkpoints/run_finetune \
  --resume_from checkpoints/pretrained/best.pt
```

## Generate from a prompt

```bash
python generate.py \
  --checkpoint checkpoints/run1/best.pt \
  --prompt "ROMEO:" \
  --gen_len 256 \
  --steps 24 \
  --temperature 0.9 \
  --top_k 16 \
  --verbose \
  --show_every 1
```

## Open the visual app

```bash
streamlit run app.py
```

The app lets you:

- type a prompt
- adjust `gen_len`, `steps`, `temperature`, and `top_k`
- watch intermediate denoising frames in separate panels
- inspect the raw frame data if needed

## Notes

- The tokenizer is hybrid: all seen single characters are included, and common digraphs/trigraphs such as `th`, `sh`, `ch` can also become tokens when frequent enough.
- The model is bidirectional because masked diffusion predicts masked tokens from both left and right context.
- Prompted generation works by keeping the prompt fixed and denoising the masked suffix.
- Training writes `checkpoints/run1/train_log.jsonl`, `last.pt`, and `best.pt` so you can inspect progress step by step.
- `--auto_resume` will pick `best.pt` first, then `last.pt`, from the target save directory.
- The clean block-word frontend uses token-halo plus side-context local windows: with `--local_neighbor_radius_blocks 1` and `--local_radius 8`, each block sees `[left_side_mean, 8 left chars, 16 center chars, 8 right chars, right_side_mean]`.
- The center block is sliced back from positions `9:25` in that 34-token window, so logits stay aligned with the original 16-token block targets.
- Use `--objective_mode mixed|denoise|prefix` to choose the training stage explicitly. `mixed` preserves the existing `--denoise_prob` behavior.
- With `--verbose`, generation prints the partially denoised text at every step.
- The Streamlit app is the easiest place to inspect generation visually.

## Main Architecture

The main baseline path is now:

```bash
--frontend_type block_word --local_neighbor_radius_blocks 1
```

It uses:

- character-level input IDs
- `token_emb + time_bias`
- 16-character blocks
- token halos around each local block plus side summaries from the masked-away half of each neighboring block
- one fixed global sparse mask over block summaries: local band, sink blocks, landmarks, and dilated hops
- XSA in the global block-summary attention
- AttentionResidual history mixing between global layers
- `final_norm + tied LM head`

Recommended training run:

```bash
python train.py \
  --data_dir data/processed_char \
  --save_dir checkpoints/run_char_clean_neighbor \
  --seq_len 4096 \
  --batch_size 1 \
  --grad_accum_steps 4 \
  --d_model 256 \
  --n_heads 8 \
  --n_layers 4 \
  --max_steps 5000 \
  --frontend_type block_word \
  --block_size 16 \
  --local_radius 8 \
  --global_stride 16 \
  --global_sinks 4 \
  --local_neighbor_radius_blocks 1 \
  --use_xsa \
  --use_attention_residuals \
  --objective_mode mixed \
  --denoise_prob 0.75 \
  --init_from checkpoints/run_clean_block_word/best.pt
```

### Important checkpoint behavior

- `--resume_from` is for continuing the exact same architecture and can restore optimizer/scheduler state.
- `--init_from` is for starting a new experiment from overlapping weights only. This is the safe path when switching from earlier local-window variants to the clean token-halo plus side-context model.
- To keep the old weights downloadable, point a new run at a fresh `--save_dir` instead of reusing the directory that contains the checkpoint you want to preserve.

## Example Outputs

For a quick visual check of what the current best checkpoints generate, see:

- [docs/generation_showcase.md](/Users/sargisvardanyan/Downloads/char_diffusion_project/docs/generation_showcase.md)

That file includes:

- a short generation pipeline diagram
- text samples from the current better checkpoints
- a cautious comparison against the dataset and sparse-attention literature
- a short note on what this project does better and what it still does worse

## Verify training

Run a short smoke test to confirm updates and checkpointing:

```bash
python train.py \
  --data_dir data/processed_tinyshakespeare \
  --save_dir /tmp/train_smoke \
  --seq_len 64 \
  --batch_size 2 \
  --grad_accum_steps 2 \
  --d_model 64 \
  --n_heads 4 \
  --n_layers 1 \
  --max_steps 2 \
  --eval_every 1 \
  --log_every 1
```

## Evaluate

```bash
python evaluate.py \
  --checkpoint checkpoints/run1/best.pt \
  --data_dir data/processed \
  --batch_size 4
```

## Suggested project path on conda

```bash
conda create -n ML_Latest python=3.11
conda activate ML_Latest
pip install -r requirements.txt
```
