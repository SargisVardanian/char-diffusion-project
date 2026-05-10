# Prefix Adaptation Current Results

Date: 2026-04-26

## Confirmed Current State

The adaptation run was resumed from:

```bash
checkpoints/run_clean_block_word/last.pt
```

Observed resume line:

```text
Resumed from checkpoints/run_clean_block_word/last.pt | step=17600 epoch=88 next_shard=0
```

The active run is now prefix-only:

```text
denoise_prob=0.0
```

The prefix objective has been changed from a long masked suffix to a next-span objective:

```text
visible prefix -> predict the next token by default
```

Current defaults in code:

```text
prefix_tail_len=1
prefix_min_context_len=128
prefix_max_context_len=256
```

For the next continuation run, override `prefix_max_context_len` to `2048`.

## What the Old Logs Showed

Before the objective fix, the run used a harder masked-suffix-style continuation task and the reported prefix metric plateaued.

Observed train prefix losses:

```text
step=17620 prefix loss=2.8113
step=17640 prefix loss=2.8600
step=17660 prefix loss=2.8293
step=17680 prefix loss=2.8648
step=17700 prefix loss=2.9062
step=17720 prefix loss=2.9493
step=17740 prefix loss=2.8445
step=17760 prefix loss=2.7506
step=17780 prefix loss=2.8525
step=17800 prefix loss=2.8860
```

Observed eval at that point:

```text
step=17800 val_loss=0.9787 prefix_val_loss=2.9492 char_masked_acc=0.7073 whole_word_recovery_rate=0.5960 avg_span_recovery_ratio=0.7812
```

Later eval points:

```text
step=18000 val_loss=1.2237 prefix_val_loss=2.9526
step=18200 val_loss=1.3338 prefix_val_loss=2.9520
step=18400 val_loss=1.3858 prefix_val_loss=2.9451
```

Interpretation:

```text
exp(2.86) ~= 17.5
```

So the model was above random character guessing, but it was not learning robust continuation under the old objective.

## Denoise Quality Was Still Healthy

The denoise metric stayed good while prefix adaptation lagged:

| epoch | step | val_loss | char_masked_acc | whole_word_recovery_rate | avg_span_recovery_ratio |
|---:|---:|---:|---:|---:|---:|
| 68 | 13600 | 0.8166 | 0.7568 | 0.6499 | 0.8157 |
| 69 | 13800 | 0.8128 | 0.7582 | 0.6489 | 0.8156 |
| 70 | 14000 | 0.8144 | 0.7584 | 0.6496 | 0.8161 |
| 71 | 14200 | 0.8097 | 0.7608 | 0.6546 | 0.8183 |
| 72 | 14400 | 0.8087 | 0.7598 | 0.6530 | 0.8176 |

That means the base checkpoint was still useful; the problem was the continuation objective mismatch.

## Code Changes Applied

1. `make_prefix_next_span_batch` now implements a true next-span objective:

```text
visible prefix: [0 : context_len]
target span:    [context_len : context_len + span_len]
future hidden:  everything after the target span is masked/padded
```

2. `train.py` now evaluates prefix with the same window settings used in training.

3. `train.py` help text now describes the prefix arguments as next-span settings, not long-horizon suffix settings.

4. `best.pt` selection can follow `prefix_val_loss` when the run is prefix-only.

5. The Streamlit UI now defaults to `left_to_right` generation when the loaded checkpoint is a prefix checkpoint.

6. `left_to_right` generation now supports `generation_chunk_size`, so prefix checkpoints can be tested with the same chunk length as the training `prefix_tail_len`.

7. Strict continuation defaults are now `generation_mode=left_to_right` and `generation_chunk_size=1`.

8. Overfit debug mode now prints `TRAINING BUG SUSPECTED` if fixed-batch next-token loss remains above the configured threshold.

## Local Checks

These suspected stale-code issues were checked directly:

```text
tail_len=256 hardcoded in train.py: not found
prefix_max_context_len argument: present
generation_mode / left_to_right: present in generate.py and app.py
generation_chunk_size: present, default 1 for quality checks
future suffix leakage: not present; context_len:valid_len is hidden
```

`make_prefix_lm_batch` remains as a compatibility wrapper, but it delegates to `make_prefix_next_span_batch`.

## Current Conclusion

The old plateau was not just a batch-size problem. It came from asking a denoising-style transformer to predict a long masked continuation without teacher forcing.

The next-span objective is the correct adaptation phase for this model:

```text
visible prefix -> predict short next chunk -> repeat iteratively at generation time
```

## Recommended Next Run

Use a separate save directory and keep this phase prefix-only:

```bash
.venv/bin/python train.py \
  --data_dir data/processed_char \
  --save_dir checkpoints/run_prefix_next_char_v1 \
  --init_from checkpoints/run_clean_block_word/best.pt \
  --denoise_prob 0.0 \
  --prefix_tail_len 1 \
  --prefix_min_context_len 128 \
  --prefix_max_context_len 2048 \
  --batch_size 4 \
  --grad_accum_steps 8 \
  --lr 3e-5 \
  --warmup_steps 200 \
  --max_steps 22000 \
  --best_metric prefix_val_loss
```

## Sanity Check Before Long Training

Run an overfit test on one batch first:

```bash
.venv/bin/python train.py \
  --data_dir data/processed_char \
  --save_dir /tmp/prefix_overfit_check \
  --init_from checkpoints/run_clean_block_word/best.pt \
  --denoise_prob 0.0 \
  --prefix_tail_len 1 \
  --prefix_min_context_len 128 \
  --prefix_max_context_len 2048 \
  --batch_size 4 \
  --grad_accum_steps 4 \
  --lr 1e-4 \
  --warmup_steps 0 \
  --overfit_prefix_batch_steps 1000 \
  --overfit_prefix_bug_threshold 1.0 \
  --best_metric prefix_val_loss
```

Expected signal:

```text
fixed-batch next-token loss should fall below 0.5-1.0
```

## Generation Check

For strict continuation quality checks, use `left_to_right` with chunk size 1. Do not use chunk size 8 as the main quality check because positions inside a chunk do not condition on earlier positions inside the same chunk.

```bash
.venv/bin/python generate.py \
  --checkpoint checkpoints/run_prefix_next_char_v1/best.pt \
  --prompt "once upon a time " \
  --generation_mode left_to_right \
  --generation_chunk_size 1 \
  --gen_len 512 \
  --temperature 0.6 \
  --top_k 8
```
