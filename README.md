# Prompt Repetition Experiment

Replicating **["Prompt Repetition Improves Non-Reasoning LLMs"](https://arxiv.org/abs/2512.14982)** (Leviathan, Kalman, Matias — Google Research) on small open-source models using Google Colab.

The paper shows that simply repeating the user prompt within a single request improves accuracy on benchmarks — without increasing output tokens or latency. Transformers are causal (left-to-right), so the second copy can fully attend to the first, giving the model a richer, quasi-bidirectional understanding before generating.

**This repo tests whether the effect holds for small (0.5B–9B) open-source LLMs.**

---

## The verdict so far

**Repeating the prompt reproduced the paper's effect on one of two standard
benchmarks.** On Qwen2.5-1.5B:

| Benchmark | Baseline | Best repetition | Delta | McNemar p | Held up? |
|---|---|---|---|---|---|
| **ARC-Challenge** | 22% | **44%** (repeat x3) | +22pp | **0.022** | **Yes** |
| OpenBookQA | 32% | 36% (repeat x2) | +4pp | 0.773 | No |
| NameIndex | 2.0% | 8.0% (repeat x3) | +6pp | not tested | Directional only |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-dark.png">
  <img alt="Accuracy by prompt variant across three benchmarks. ARC-Challenge rises from 22% to 44%; OpenBookQA is flat." src="docs/assets/results-light.png">
</picture>

Repeating the prompt doubled ARC-Challenge accuracy for free — no extra output
tokens, no extra latency. On OpenBookQA the same intervention did nothing
(p = 0.773), which is the more useful half of the result: the effect is
task-dependent, not a general free lunch.

**Scope, stated plainly.** These are preliminary numbers: one model
(Qwen2.5-1.5B) at n = 50 per benchmark. The other eight models in the registry
are wired up but have not been run. At n = 50 the confidence intervals are wide,
and the NameIndex gain is directional only — the paper's headline 21% to 97%
jump is expected to need 7B+, which is the next thing to run.

---

## Quick Start (Colab)

1. Upload `notebooks/colab_full_run.ipynb` to Google Colab
2. Set runtime to **GPU** (A100 recommended, T4 also works)
3. **Run All** — installs deps, loads model, runs all benchmarks, saves results

To switch models, change one line:

```python
MODEL_NAME = "qwen2.5-7b"  # see full list in src/config.py
```

---

## Repository Structure

```
prompt-repetition-experiment/
├── README.md                 # This file
├── plan.md                   # Detailed experiment plan and methodology
├── pyproject.toml            # Python package config and dependencies
│
├── src/                      # Core library
│   ├── __init__.py
│   ├── config.py             # Model registry, benchmark configs, generation defaults
│   ├── prompt_templates.py   # Prompt builders for all variants (baseline, repeat, options-first)
│   ├── eval_utils.py         # Evaluation loop with single + batched generation
│   ├── nameindex.py          # Custom NameIndex benchmark (paper's key demo task)
│   └── stats.py              # McNemar's test and statistical comparison utilities
│
├── notebooks/
│   ├── colab_full_run.ipynb           # Self-contained Colab notebook (all-in-one)
│   ├── 01_setup_and_baseline.ipynb    # GPU setup, model loading, baseline scores
│   ├── 02_prompt_repetition_eval.ipynb # All prompt variants + significance tests
│   ├── 03_nameindex_custom_benchmark.ipynb # NameIndex positional retrieval task
│   ├── 04_analysis_and_plots.ipynb    # Cross-model analysis and publication figures
│   └── 05_stretch_goals.ipynb         # CoT + repetition, verbose repetition, attention viz
│
├── results/                  # Evaluation outputs (CSVs, gitignored)
│   ├── baseline/             # Baseline-only evaluation results
│   └── repeated/             # All variant results, summaries, comparisons
│
└── plots/                    # Generated figures (PNGs, gitignored)
```

---

## Models

Nine models across three families, from 0.5B to 9B parameters. Small models run in full precision on A100; 7B+ use 4-bit quantization.

| Model | Params | Family | Quantized | Batch Size |
|-------|--------|--------|-----------|------------|
| `qwen2.5-0.5b` | 0.5B | Qwen | No | 32 |
| `qwen2.5-1.5b` | 1.5B | Qwen | No | 32 |
| `qwen2.5-3b` | 3B | Qwen | No | 16 |
| `qwen2.5-7b` | 7B | Qwen | 4-bit | 8 |
| `llama3.2-1b` | 1B | Llama | No | 32 |
| `llama3.2-3b` | 3B | Llama | No | 16 |
| `llama3.1-8b` | 8B | Llama | 4-bit | 8 |
| `gemma2-2b` | 2B | Gemma | No | 16 |
| `gemma2-9b` | 9B | Gemma | 4-bit | 8 |

All models are loaded via [Unsloth](https://unsloth.ai) for optimized inference. When running on T4 (16GB), all models use 4-bit quantization and `batch_size=1`.

---

## Benchmarks

| Benchmark | Type | Samples | Source |
|-----------|------|---------|--------|
| **ARC-Challenge** | Multiple-choice science QA | 1,119 | `allenai/ai2_arc` |
| **OpenBookQA** | Multiple-choice science QA | 500 | `allenai/openbookqa` |
| **GSM8K** | Math word problems | 1,319 | `openai/gsm8k` |
| **HellaSwag** | Sentence completion | 10,042 | `Rowan/hellaswag` |
| **NameIndex** | Positional name retrieval (custom) | 150 | Generated (see `src/nameindex.py`) |

---

## Prompt Variants

| Variant | Description |
|---------|-------------|
| `baseline` | Question asked once, standard format |
| `repeat_x2` | Entire prompt repeated twice before answer |
| `repeat_x3` | Entire prompt repeated three times |
| `options_first` | Answer choices listed before the question |
| `options_first_x2` | Options-first format repeated twice |

---

## How to Run

### Option A: Colab (recommended)

Upload `notebooks/colab_full_run.ipynb` to Colab and run all cells. Everything is self-contained — no repo clone needed.

### Option B: Local / Colab with repo

```bash
git clone https://github.com/<your-username>/prompt-repetition-experiment.git
cd prompt-repetition-experiment
pip install -e .

# Optional: install flash-attn for A100
pip install -e ".[a100]"
```

Then run notebooks in order:

| Notebook | Purpose |
|----------|---------|
| `01_setup_and_baseline.ipynb` | Load model, verify GPU, run baseline |
| `02_prompt_repetition_eval.ipynb` | Test all prompt variants, significance tests |
| `03_nameindex_custom_benchmark.ipynb` | NameIndex task with position analysis |
| `04_analysis_and_plots.ipynb` | Aggregate results across models, generate figures |
| `05_stretch_goals.ipynb` | CoT + repetition, verbose repetition, attention viz |

### Key Parameters

In any notebook, configure these variables:

```python
MODEL_NAME = "qwen2.5-1.5b"  # Which model to evaluate
LIMIT = 50                     # Samples per benchmark (None = full eval)
BATCH_SIZE = 16                # Auto-detected from GPU, override if needed
```

---

## Full results (Qwen2.5-1.5B, n=50)

### Standard Benchmarks

| Benchmark | Baseline | Repeat x2 | Repeat x3 | Options-First |
|-----------|----------|-----------|-----------|---------------|
| ARC-Challenge | 22% | 40% | **44%** | 26% |
| OpenBookQA | 32% | 36% | 30% | 28% |

### Statistical Significance (McNemar's test)

| Benchmark | Variant | Delta | p-value | Significant |
|-----------|---------|-------|---------|-------------|
| ARC-Challenge | repeat_x2 | +18pp | 0.081 | Yes (p<0.1) |
| ARC-Challenge | repeat_x3 | +22pp | **0.022** | Yes |
| OpenBookQA | repeat_x2 | +4pp | 0.773 | No |

### NameIndex

| Variant | Accuracy |
|---------|----------|
| Baseline | 2.0% |
| Repeat x2 | 6.7% |
| Repeat x3 | 8.0% |

ARC-Challenge shows statistically significant improvement from prompt repetition, doubling accuracy. NameIndex improves directionally but remains low at 1.5B scale — larger models (7B+) are expected to show the dramatic gains from the paper (21% to 97%).

> These are preliminary results on 50 samples. Run with `LIMIT=None` for full evaluation.

---

## Methodology

- **Greedy decoding** (`temperature=0`, `do_sample=False`) for deterministic outputs
- **McNemar's test** (p < 0.1) for statistical significance on paired binary outcomes
- **Left-padded batched generation** for throughput on A100
- **Per-sample tracking** of accuracy, latency, and output token counts

See [plan.md](plan.md) for the full experiment design, hypothesis, and methodology details.

---

## Dependencies

Core:
- `torch>=2.1.0`, `transformers>=4.40.0`, `accelerate>=0.27.0`
- `unsloth`, `bitsandbytes>=0.43.0`
- `datasets>=2.18.0`, `lm-eval>=0.4.0`
- `scipy>=1.12.0`, `pandas>=2.2.0`, `matplotlib>=3.8.0`, `seaborn>=0.13.0`

Optional (A100):
- `flash-attn>=2.5.0`

---

## References

| Resource | Link |
|----------|------|
| Original paper | [arxiv.org/abs/2512.14982](https://arxiv.org/abs/2512.14982) |
| Re-Reading Improves Reasoning (related) | [arxiv.org/abs/2309.06275](https://arxiv.org/abs/2309.06275) |
| Unsloth | [github.com/unslothai/unsloth](https://github.com/unslothai/unsloth) |
| lm-evaluation-harness | [github.com/EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) |

---

## License

This is a research replication project for educational purposes.
