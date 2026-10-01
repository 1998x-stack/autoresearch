# Autoresearch — Architecture & Design

## Overview

Autoresearch is Karpathy's experiment in autonomous LLM pretraining research. The core idea: **an AI agent autonomously modifies `train.py` to minimize `val_bpb`**, running ~5 minute experiments in a loop overnight while the human sleeps.

The repo is deliberately minimal — only three files that matter:

| File | Lines | Role | Modified by |
|------|-------|------|-------------|
| `prepare.py` | 389 | Constants, data prep, tokenizer, dataloader, evaluation | **Read-only** |
| `train.py` | 630 | GPT model, Muon+AdamW optimizer, training loop | **AI agent** |
| `program.md` | 114 | Agent instructions and experiment protocol | **Human** |

## Data Flow

```
 HuggingFace                   prepare.py                       train.py
 ┌──────────┐    ┌──────────────────────────────┐    ┌─────────────────────────┐
 │climbmix  │───▶│ download_data()               │    │                         │
 │400b-shuffle│   │   → ~/.cache/autoresearch/    │    │ GPT(config)             │
 │(6542     │    │     data/shard_*.parquet       │    │   ↓                     │
 │ shards)  │    │                                │    │ setup_optimizer()       │
 └──────────┘    │ train_tokenizer()              │    │   → MuonAdamW           │
                 │   → rustbpe train              │    │                         │
                 │   → tiktoken save to .pkl      │    │ make_dataloader()       │
                 │   → token_bytes.pt for BPB     │◀───│   → infinite iterator    │
                 │                                │    │                         │
                 │ Tokenizer wrapper class        │    │ Training loop:          │
                 │   → encode/decode/bos          │    │   for step in ∞:        │
                 │                                │    │     grad_accum → step   │
                 │ make_dataloader(tokenizer)     │    │     if time ≥ 300s:     │
                 │   → BOS-aligned best-fit pack  │    │       break             │
                 │   → GPU-pinned async transfer  │    │                         │
                 │                                │    │ evaluate_bpb(model)     │
                 │ evaluate_bpb(model)            │    │   → val_bpb printed     │
                 │   → Bits Per Byte metric       │    └─────────────────────────┘
                 │   → Fixed val shard 06542      │
                 └──────────────────────────────┘
```

### Key Design Decisions

1. **Single-file agent edit surface.** The agent only touches `train.py`. This keeps diffs small and reviewable.
2. **Fixed 5-minute time budget.** `TIME_BUDGET = 300` in `prepare.py`. Training always runs for exactly 5 minutes of wall-clock time (excluding startup/compilation). This makes experiments directly comparable — more steps means faster code, not more training.
3. **Vocabulary-independent metric.** `val_bpb` (Bits Per Byte) divides cross-entropy by actual UTF-8 byte lengths of target tokens. Unlike perplexity, this is comparable even when vocab size changes.
4. **100% packing utilization.** The dataloader uses best-fit document packing with no padding tokens. Shortest doc gets cropped only when absolutely necessary to fill a row.
5. **Self-contained.** No distributed training, no complex configs, no external services. One GPU, one file, one metric.
6. **No CLI flags.** All hyperparameters are module-level constants in `train.py`. The agent edits them directly.

---

## `prepare.py` — Immutable Foundation

### Constants (lines 26-32)

```python
MAX_SEQ_LEN = 2048        # Context length for both train and eval
TIME_BUDGET = 300         # Exactly 5 minutes of wall-clock training time
EVAL_TOKENS = 40 * 524288 # ~21M tokens for validation evaluation
```

These are **never modified** — they are the fixed reference frame that makes all experiments comparable.

### Configuration (lines 34-50)

| Config | Value | Notes |
|--------|-------|-------|
| `CACHE_DIR` | `~/.cache/autoresearch/` | All persistent data lives here |
| `BASE_URL` | HuggingFace climbmix-400b-shuffle | 400B token dataset, shuffled |
| `MAX_SHARD` | 6542 | Last shard index |
| `VAL_SHARD` | 6542 (same as MAX) | Pinned validation shard — never trains on it |
| `VOCAB_SIZE` | 8192 | BPE vocabulary size |
| `SPLIT_PATTERN` | GPT-4 style regex | Controls BPE merging boundaries |
| `SPECIAL_TOKENS` | 4 reserved tokens | `<\|reserved_0\|>` = BOS |

### Data Download (lines 56-113)

- Downloads Parquet shards from HuggingFace with 5-retry exponential backoff
- Parallel downloads via `multiprocessing.Pool` (default 8 workers)
- Atomic writes: download to `.tmp`, then `os.rename` to final path
- Validates existing files — skips already downloaded shards
- Always includes the pinned validation shard (`shard_06542.parquet`)

### Tokenizer Training (lines 117-203)

Uses a three-stage process:

1. **Train with `rustbpe`**: Streams documents from Parquet shards through a Python iterator, trains BPE merges using a GPT-4 style split pattern. Caps at 1B characters / 10K chars per document.
2. **Convert to `tiktoken`**: Wraps the trained merges in a `tiktoken.Encoding` object and pickles it.
3. **Build `token_bytes.pt`**: Pre-computes the UTF-8 byte length of every token in the vocabulary. Special tokens get 0 bytes. This lookup table is used by `evaluate_bpb()` to compute the vocabulary-independent metric.

### Tokenizer Wrapper (lines 209-245)

Thin wrapper around `tiktoken.Encoding` providing:
- `from_directory()` — loads pickled encoding
- `encode(text, prepend=BOS)` — supports single string and batch list encoding
- `decode(ids)` — standard decoding
- `get_vocab_size()` / `get_bos_token_id()` — accessors

### Dataloader — `make_dataloader()` (lines 254-337)

**This is the most sophisticated data pipeline component.** It implements BOS-aligned best-fit packing with 100% utilization.

**Architecture:**
```
_document_batches(split)           Infinite iterator over Parquet row groups
        ↓
    (text batches, epoch)
        ↓
make_dataloader(tokenizer, B, T)
        ↓
  refill_buffer()                   Encodes batches + prepends BOS
        ↓
  Best-fit packing loop             For each row in [0, B):
        ↓                             Try to fit largest doc entirely
  Pre-allocated GPU buffers          If no doc fits: crop shortest doc
        ↓
  yield (inputs, targets, epoch)    CPU pinned → GPU async copy
```

**Key details:**
- `B` = `DEVICE_BATCH_SIZE`, `T` = `MAX_SEQ_LEN`
- Each row has `T + 1` capacity (the +1 provides the shift for inputs→targets)
- Every document is prepended with BOS token before packing
- `buffer_size=1000` documents are kept in memory for the best-fit algorithm
- Validation uses only the pinned `shard_06542.parquet`
- Training iterates over all other shards, looping infinitely
- GPU buffers are pre-allocated with `pin_memory=True` for async CPU→GPU transfer

### Evaluation — `evaluate_bpb()` (lines 343-365)

The canonical metric that **must not be changed**:

```
BPB = (sum per-token cross-entropy in nats) / (ln(2) × sum target byte lengths)
```

**Steps:**
1. Load the `token_bytes` lookup tensor onto GPU
2. Create a validation dataloader with `MAX_SEQ_LEN` context
3. Run `EVAL_TOKENS // (B * T)` validation steps
4. For each step: compute per-token loss with `reduction='none'`, mask out special tokens (byte length = 0), accumulate nats and bytes
5. Convert nats/byte → bits/byte by dividing by `ln(2)`

This metric is vocabulary-size independent because it divides by actual byte counts, not token counts.

---

## `train.py` — Agent Edit Surface

### Module-Level Hyperparameters (lines 428-451)

All training knobs are module-level constants — no CLI, no config files. The agent edits these directly.

**Model architecture:**
| Variable | Default | Role |
|----------|---------|------|
| `ASPECT_RATIO` | 64 | `model_dim = depth × 64`, rounded to HEAD_DIM |
| `HEAD_DIM` | 128 | Target dimension per attention head |
| `WINDOW_PATTERN` | "SSSL" | Per-layer window: S=half context, L=full context |
| `DEPTH` | 8 | Primary model size knob (number of layers) |

**Optimization:**
| Variable | Default | Role |
|----------|---------|------|
| `TOTAL_BATCH_SIZE` | `2**19` (524K) | Tokens per optimizer step |
| `DEVICE_BATCH_SIZE` | 128 | Per-GPU batch (reduce if OOM) |
| `EMBEDDING_LR` | 0.6 | LR for token embeddings (Adam) |
| `UNEMBEDDING_LR` | 0.004 | LR for lm_head (Adam) |
| `MATRIX_LR` | 0.04 | LR for transformer matrices (Muon) |
| `SCALAR_LR` | 0.5 | LR for per-layer scalars (Adam) |
| `WEIGHT_DECAY` | 0.2 | Cautious weight decay (Muon only) |
| `ADAM_BETAS` | (0.8, 0.95) | Adam β₁, β₂ |
| `WARMUP_RATIO` | 0.0 | Fraction of time budget for LR warmup |
| `WARMDOWN_RATIO` | 0.5 | Fraction of time budget for LR decay |
| `FINAL_LR_FRAC` | 0.0 | Final LR as fraction of initial (→ 0) |

**Model size derivation:**
```python
model_dim = ceil(depth × ASPECT_RATIO / HEAD_DIM) × HEAD_DIM
num_heads = model_dim / HEAD_DIM
```
Default: depth=8 → `model_dim = 512`, `num_heads = 4`

**Gradient accumulation:**
```python
grad_accum_steps = TOTAL_BATCH_SIZE / (DEVICE_BATCH_SIZE × MAX_SEQ_LEN)
```
Default: `524288 / (128 × 2048) = 2` accumulation steps

### GPT Model Architecture (lines 28-291)

The model is a modern decoder-only transformer with several nanochat innovations:

**Layer structure:**
```
Input tokens (B, T)
    ↓
wte (nn.Embedding) → BF16 cast
    ↓
RMSNorm
    ↓ x0 saved
For each block i:
    resid[i] * x + x0[i] * x0          ← Skip-init residual
    ↓
    [Value Embedding lookup (alternating layers)]
    ↓
    CausalSelfAttention:
      QKV projections
      Value residual gate (ResFormer, if VE present)
      RoPE (rotary position embeddings)
      QK norm
      Flash Attention 3 (causal, windowed)
      Output projection
    ↓ + residual
    RMSNorm
    ↓
    MLP: fc → ReLU² → proj
    ↓ + residual
    ↓
RMSNorm
    ↓
lm_head → softcap(tanh(logits/15)) × 15
    ↓
Cross-entropy loss
```

**Key architectural features:**

1. **RMSNorm** (`norm()`): Simple `F.rms_norm(x, (x.size(-1),))` — no learned parameters.

2. **Skip-init Residuals**: Each layer applies `resid_lambdas[i] * x + x0_lambdas[i] * x0` before the block. The `resid_lambdas` are initialized to 1.0 and `x0_lambdas` to 0.1. This provides a direct path from the embedding to every layer, stabilizing training at initialization.

3. **Value Embeddings (ResFormer)**: Alternating layers have a value embedding lookup table (`nn.Embedding(vocab_size, kv_dim)`). The value embedding is mixed with the computed V via an input-dependent gate:
   ```python
   gate = 2 × sigmoid(ve_gate(x[..., :32]))
   v = v + gate × ve
   ```
   This is a form of "ResFormer" — residual value embedding that gives the model direct token-level value priors. Gate weights init to zero → neutral at start (sigmoid(0)=0.5, scaled by 2 → 1.0).

4. **GQA (Grouped Query Attention)**: Default `n_head = n_kv_head` (no grouping), but `n_kv_head` can be reduced for memory savings. The architecture supports GQA natively.

5. **RoPE (Rotary Position Embeddings)**: Standard rotary embeddings precomputed for 10× `sequence_len` (to handle potential sequence length growth). Applied to Q and K before attention.

6. **QK Normalization**: After RoPE, both Q and K are RMSNorm'd. This stabilizes attention logit magnitudes.

7. **Flash Attention 3**: Uses the `kernels` package to auto-select FA3. Hopper GPUs (capability 9.0) get `varunneal/flash-attention-3`, others get `kernels-community/flash-attn3`. Supports per-layer sliding window attention.

8. **Windowed Attention**: The `WINDOW_PATTERN` string controls per-layer window sizes. "L" = full context (2048), "S" = half context (1024). Pattern repeats modulo length, and the **last layer always gets full context**. Default "SSSL" = [1024, 1024, 1024, 2048, 1024, 1024, 1024, 2048] for depth=8.

9. **ReLU² MLP**: `F.relu(x).square()` — squaring the ReLU output provides a sharper nonlinearity while maintaining the gating behavior. Expansion ratio is 4× (standard).

10. **Logit Softcap**: Output logits are passed through `15 × tanh(logits / 15)` before loss computation. This prevents extreme logit values from destabilizing training, especially useful with large learning rates.

11. **Weight Initialization**:
    - Embedding: `N(0, 1)`
    - LM head: `N(0, 0.001)` (small init to start with near-uniform predictions)
    - QKV weights: `U(-s, s)` where `s = √3 / √d_model`
    - Output projections (attn proj, MLP proj): **zero** init
    - Value embeddings: `U(-s, s)`
    - VE gates: **zero** init

### Optimizer — MuonAdamW (lines 293-426)

A **combined optimizer** that applies different update rules to different parameter types:

| Parameter kind | Optimizer | Update rule |
|---------------|-----------|-------------|
| `adamw` | AdamW | Standard Adam with decoupled weight decay |
| `muon` | Muon | Momentum + Newton-Schulz orthogonalization + NorMuon variance reduction |

**Muon (MomentUm Orthogonalized by Newton-schulz):**

The Muon optimizer is applied to 2D matrix parameters (Linear layer weights). Its key insight: instead of applying weight decay uniformly, only apply it when the gradient and parameter have the **same sign** (cautious weight decay).

Steps per Muon update:
1. **Nesterov momentum**: `m ← β₁·m + (1-β₁)·g`, then `g ← g + β₁·m`
2. **Polar Express orthogonalization** (Newton-Schulz iteration): Project the gradient matrix to the nearest semi-orthogonal matrix. Uses 5-step coefficients tuned for fast convergence.
3. **NorMuon variance reduction**: Compute mean squared gradient per row/column, apply EMA (β₂=0.95), then rescale to maintain consistent RMS update magnitude.
4. **Cautious weight decay**: Only apply weight decay where `gradient · parameter ≥ 0` (i.e., gradient pushes parameter away from zero).
5. **Parameter update**: `param -= lr × (orthogonalized_grad + wd × param × mask)`

**Design notes:**
- 0-D CPU tensors are used for scalar hyperparameters to avoid `torch.compile` recompilation when values change (since compiled graphs bake in tensor values).
- Parameters with the same shape are stacked and processed in one fused kernel call.
- LR is scaled by `max(1, rows/cols)^0.5` to account for matrix aspect ratio.

**Parameter group assignment:**
| Group | Parameters | Optimizer | LR |
|-------|-----------|-----------|-----|
| lm_head | `lm_head.weight` | AdamW | 0.004 × dmodel_scale |
| embedding | `wte.weight` | AdamW | 0.6 × dmodel_scale |
| value_embeds | All `value_embeds.*.weight` | AdamW | 0.6 × dmodel_scale |
| resid | `resid_lambdas` | AdamW | 0.5 × 0.01 |
| x0 | `x0_lambdas` | AdamW | 0.5 (β=(0.96, 0.95)) |
| matrix-{shape} | Per-shape groups | Muon | 0.04 (no dmodel scaling) |

### Training Loop (lines 534-630)

**Schedule design:**
- **LR**: Warmup (0% of time) → Constant → Cosine-like cooldown (50% of time → 0)
- **Muon momentum**: `0.85 → 0.95` over first 300 steps
- **Weight decay**: Linear decay `0.2 → 0` over the time budget

**Loop structure:**
```
while True:
    synchronize() → t0
    for micro_step in grad_accum_steps:
        with autocast(bf16):
            loss = model(x, y) / grad_accum_steps
        loss.backward()
        prefetch next batch

    update schedules (LR, momentum, weight_decay)
    optimizer.step()
    zero_grad()

    if loss is NaN or > 100: FAIL

    synchronize() → t1
    if step > 10:
        total_training_time += dt    # Exclude first 10 steps (compilation)

    log progress

    # GC management
    if step == 0: gc.collect(); gc.freeze(); gc.disable()
    elif (step+1) % 5000 == 0: gc.collect()

    if step > 10 and total_training_time >= TIME_BUDGET:
        break
```

**Key details:**
- First 10 steps are excluded from time tracking to account for `torch.compile` warmup (which is done inline via `@torch.compile` decorators on the step functions)
- Python GC is disabled after first collection because it causes ~500ms stalls
- NaN/exploding loss detection triggers immediate exit with "FAIL"
- Progress is printed on a single `\r` line for log readability
- After the loop: run `evaluate_bpb()`, compute MFU, print final summary

### Output Format (lines 621-630)

```
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

The agent greps for `^val_bpb:` to extract the key metric.

---

## `program.md` — Agent Protocol

The `program.md` file is the "skill" for the AI agent. It defines:

1. **Setup protocol**: Create branch `autoresearch/<tag>`, read all in-scope files, verify data, initialize `results.tsv`.
2. **Experiment loop**: Modify `train.py` → commit → run `uv run train.py > run.log 2>&1` → grep results → log to TSV → keep if improved, reset if not.
3. **Logging format**: Tab-separated TSV with columns: `commit`, `val_bpb`, `memory_gb`, `status`, `description`.
4. **Decision criteria**: `val_bpb` lower = keep (advance branch), higher/equal = discard (git reset), crash = log and continue.
5. **Constraints**: Never modify `prepare.py`, never install packages, fixed 5-min budget, VRAM is soft constraint.
6. **Simplicity bias**: Small improvement + ugly code = not worth it. Simplification + same performance = keep.
7. **Autonomy mandate**: "NEVER STOP" — the agent must continue indefinitely without asking permission.

### Agent View of the System

From the agent's perspective, the world looks like this:

```
Read-only world:
  prepare.py     → Constants (MAX_SEQ_LEN, TIME_BUDGET)
                  → Tokenizer (Tokenizer.from_directory())
                  → Dataloader (make_dataloader)
                  → Evaluation (evaluate_bpb)
  pyproject.toml → Available packages (can't add more)

Mutable world:
  train.py       → Everything is fair game
                  → Hyperparameters (DEPTH, LRs, batch sizes)
                  → Model architecture (GPTConfig, Block, MLP)
                  → Optimizer (MuonAdamW, scheduler functions)
                  → Training loop (gradient accumulation, logging)

Output:
  results.tsv    → (NEVER commit)
  run.log        → Training output
```

---

## Dependency Graph

```
train.py imports from prepare.py:
  MAX_SEQ_LEN        → model config, dataloader, gradient accumulation
  TIME_BUDGET        → training loop exit condition, schedule progress
  Tokenizer           → from_directory(), get_vocab_size()
  make_dataloader    → infinite training data iterator
  evaluate_bpb       → final validation metric

train.py imports from kernels:
  get_kernel         → auto-select Flash Attention 3 kernel

External dependencies:
  torch==2.9.1       → CUDA 12.8, bfloat16 autocast, torch.compile
  rustbpe            → BPE tokenizer training
  tiktoken           → tokenizer encoding format
  pyarrow            → Parquet file reading
  requests           → shard downloads
  numpy, pandas      → data utilities
```

## File Permissions

| File | gitignored? | Notes |
|------|-------------|-------|
| `prepare.py` | No | Immutable — agent must never modify |
| `train.py` | No | Agent's edit surface |
| `program.md` | No | Human-edited agent instructions |
| `results.tsv` | **Yes** | Deliberately untracked — experiment log |
| `AGENTS.md` | **Yes** | Generated per-session by launchers |
| `CLAUDE.md` | **Yes** | Generated per-session by launchers |
| `run.log` | Depends | Training output (should not be committed) |
