# Autoresearch — Quick Reference

## Commands

```bash
cd autoresearch

# One-time setup
uv sync                          # Install dependencies
uv run prepare.py                # Download data + train tokenizer (~2 min)
uv run prepare.py --num-shards -1  # Download ALL 6542 shards

# Single experiment
uv run train.py > run.log 2>&1   # Run training (5 min)

# Extract results
grep "^val_bpb:\|^peak_vram_mb:" run.log

# Run tests (none exist yet — train.py IS the test)
uv run train.py 2>&1 | grep "^val_bpb:"
```

## Key Constants (in prepare.py — NEVER modify)

| Constant | Value | Meaning |
|----------|-------|---------|
| `MAX_SEQ_LEN` | 2048 | Context length |
| `TIME_BUDGET` | 300 | Training wall-clock time (seconds) |
| `EVAL_TOKENS` | 40 × 524288 | Validation tokens |
| `VOCAB_SIZE` | 8192 | BPE vocabulary size |

## Primary Hyperparameter Knobs (in train.py)

### Model Size (primary knob)
```python
DEPTH = 8                # Number of layers → model_dim = ceil(depth × 64 / 128) × 128
                         # DEPTH=4 → 256-dim, ~12.7M params
                         # DEPTH=8 → 512-dim, ~50.3M params
                         # DEPTH=12 → 768-dim, ~112M params
```

### Batch Size
```python
DEVICE_BATCH_SIZE = 128  # Per-GPU batch (reduce if OOM)
TOTAL_BATCH_SIZE = 2**19 # Must be multiple of DEVICE_BATCH_SIZE × 2048
```

### Learning Rates
```python
EMBEDDING_LR = 0.6       # Token embeddings (AdamW)
UNEMBEDDING_LR = 0.004   # LM head (AdamW)
MATRIX_LR = 0.04         # Transformer matrices (Muon)
SCALAR_LR = 0.5          # Per-layer scalars (AdamW)
```

### Regularization
```python
WEIGHT_DECAY = 0.2       # Muon only, linear decay to 0
ADAM_BETAS = (0.8, 0.95) # β₁, β₂ for AdamW groups
```

### Schedule
```python
WARMUP_RATIO = 0.0       # Fraction of time for LR warmup (0 = none)
WARMDOWN_RATIO = 0.5     # Fraction of time for LR cooldown (0.5 = last 50%)
FINAL_LR_FRAC = 0.0      # Final LR as fraction of initial
```

### Model Architecture
```python
ASPECT_RATIO = 64        # model_dim = depth × 64 (before rounding)
HEAD_DIM = 128           # Target head dimension
WINDOW_PATTERN = "SSSL"  # Per-layer window: S=half(1024), L=full(2048)
                         # Use "L" for smaller GPUs (no banded attention)
```

## Output Format

```
---
val_bpb:          0.997900    ← THE metric (lower = better)
training_seconds: 300.1       ← Wall-clock training time
total_seconds:    325.9       ← Including startup/eval
peak_vram_mb:     45060.2     ← Peak GPU memory
mfu_percent:      39.80       ← Model FLOPs utilization vs H100 peak
total_tokens_M:   499.6       ← Total tokens processed
num_steps:        953         ← Optimizer steps
num_params_M:     50.3        ← Model parameters (millions)
depth:            8           ← Number of layers
```

## Results TSV Format

Tab-separated (NOT comma-separated):

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline run
b2c3d4e	0.993200	44.2	keep	increase MATRIX_LR to 0.06
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	    crash	double model width (OOM)
```

- `commit`: 7-char git hash
- `val_bpb`: 0.000000 for crashes
- `memory_gb`: peak_vram_mb / 1024, 0.0 for crashes
- `status`: `keep` | `discard` | `crash`
- `results.tsv` is **gitignored** — NEVER commit it

## Experiment Loop Protocol

```
LOOP FOREVER:
  1. Modify train.py (any hyperparameter, architecture, optimizer)
  2. git commit
  3. uv run train.py > run.log 2>&1
  4. grep "^val_bpb:|^peak_vram_mb:" run.log
  5. If empty → tail -50 run.log for crash trace → fix or skip
  6. Log to results.tsv
  7. If val_bpb improved → keep commit (advance branch)
  8. If val_bpb worse/equal → git reset HEAD~1 (discard)
  9. NEVER ask permission to continue
```

## Key Constraints

| Constraint | Detail |
|------------|--------|
| **Do NOT modify** | `prepare.py` |
| **Do NOT add packages** | Only what's in `pyproject.toml` |
| **Do NOT commit** | `results.tsv` |
| **Do NOT change** | `evaluate_bpb()` — the fixed metric |
| **Do NOT stop** | Agent must run indefinitely until interrupted |
| **Time limit** | Each experiment ≤ 5 min training time |
| **Timeout** | Kill and discard if run exceeds 10 min |
| **VRAM** | Soft constraint — acceptable increase for meaningful gains |
| **Simplicity** | Prefer simpler code; delete if performance unchanged |

## Cache Directory Structure

```
~/.cache/autoresearch/
├── data/
│   ├── shard_00000.parquet
│   ├── shard_00001.parquet
│   ├── ...
│   └── shard_06542.parquet    ← Pinned validation shard
└── tokenizer/
    ├── tokenizer.pkl           ← tiktoken Encoding (pickled)
    └── token_bytes.pt          ← Per-token UTF-8 byte lengths
```

## Dependencies (pyproject.toml)

| Package | Version | Role |
|---------|---------|------|
| `torch` | 2.9.1 (CUDA 12.8) | Deep learning framework |
| `kernels` | ≥0.11.7 | Flash Attention 3 kernel dispatch |
| `rustbpe` | ≥0.1.0 | Fast BPE tokenizer training |
| `tiktoken` | ≥0.11.0 | Tokenizer encoding format |
| `pyarrow` | ≥21.0.0 | Parquet file I/O |
| `requests` | ≥2.32.0 | HTTP downloads |
| `numpy` | ≥2.2.6 | Numerical utilities |
| `pandas` | ≥2.3.3 | Data manipulation |
| `matplotlib` | ≥3.10.8 | Plotting (analysis.ipynb) |

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| OOM | `DEVICE_BATCH_SIZE` too large | Reduce to 64 or 32 |
| OOM | `DEPTH` too large | Reduce depth |
| Slow | Banded attention on non-Hopper GPU | Set `WINDOW_PATTERN = "L"` |
| No data | `prepare.py` not run | `uv run prepare.py` |
| No GPU | Running on CPU/Mac | Need NVIDIA GPU (or use a fork) |
| Crash: import error | Missing `uv sync` | Run `uv sync` first |
| `results.tsv` committed | Accidentally staged | `git rm --cached results.tsv` |
