# Generation Showcase

This page is a lightweight demo for the current university project. It is not a benchmark report.

## Current Pipeline

```mermaid
flowchart LR
    A["Prompt text"] --> B["Char tokenizer"]
    B --> C["Block-word input"]
    C --> D["Local halo attention"]
    D --> E["Block summary pooling"]
    E --> F["Sparse global attention"]
    F --> G["Inject global context back"]
    G --> H["Iterative denoising / decoding"]
    H --> I["Final text"]
```

## Best Available Samples

These examples were generated from the best available checkpoints in this repo after fixing checkpoint loading:

| Checkpoint | Training target | What it tends to do |
| --- | --- | --- |
| `checkpoints/run_char_neighbor_block_v1/best.pt` | mixed denoise + prefix | Cleaner TinyStories-style short prose, still with character-level spelling noise |
| `checkpoints/run_prefix_next_char_v1/best.pt` | prefix continuation | More drift and repetition, because it was trained more narrowly on prefix continuation |

### `run_char_neighbor_block_v1/best.pt`

Prompt:

```text
once upon a time 
```

Sample:

```text
once upon a time there lived a sat named tim. heh loved to slide on his books. hut he was a toy and helpful cat. he wanted to haat his friends. he knew he was do much fun with its friends. he alked in a top oe store a
```

Second sample:

```text
once upon a time was a girl named much who was a green family that was a small in her cave. on the cake was a very smart of the little girl who liked to help me eat on the wood friends.
one day, mays she found a star
```

### `run_prefix_next_char_v1/best.pt`

Prompt:

```text
once upon a time 
```

Sample:

```text
once upon a time there was a little little boy named tim. tim loayed to play witth his toyss. this boy, a smal i was a toy car with a tree. in a small tome tomd tome to it was hore home . to he to make a boyted to share to play time. with his mo make it a birth book.
```

## What This Project Seems To Do Better

- The block-word frontend with neighbor context helps preserve short-range character continuity better than the earlier isolated block-only version.
- XSA and `AttentionResidual` keep the global path from collapsing into a purely local model.
- The mixed objective can produce a better balance between denoising and continuation than a prefix-only run.

## What It Still Does Worse

- It is still character-level, so spelling mistakes and repeated fragments are common.
- The samples are short-story biased because the main training corpus is TinyStories.
- The model still sometimes drifts across document boundaries because the corpus uses literal `<|endoftext|>` strings, not a dedicated learned EOS token.

## Why The Style Looks Like This

The dominant training corpus in `data/tinystories/input.txt` is TinyStories. That dataset is designed around simple, child-friendly English stories, so the model naturally learns openings like `once upon a time`, small characters, simple actions, and repetitive story structure.

## Short Literature Comparison

- TinyStories was introduced as a synthetic dataset of short, simple stories for language-model research in 2023. That matches the style you see in the samples here. Source: [TinyStories paper](https://arxiv.org/abs/2305.07759), 2023.
- Longformer uses sliding-window local attention with a small set of global tokens. Source: [Longformer paper](https://arxiv.org/abs/2004.05150), 2020.
- BigBird combines local, global, and random sparse attention patterns to scale to long sequences. Source: [BigBird paper](https://arxiv.org/abs/2007.14062), 2020.

Compared with those models, this project is simpler:

- it stays at the character level
- it uses block-wise local windows plus sparse block summaries instead of a general-purpose long-context encoder
- it is easier to run on a laptop, but it is not as expressive as a full long-context transformer

That is why it is a reasonable university experiment, but not a claim of state-of-the-art quality.
