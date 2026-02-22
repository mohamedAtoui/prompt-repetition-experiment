# Experiment Plan: Replicating "Prompt Repetition Improves Non-Reasoning LLMs" on Small Models

> **Paper:** [arxiv.org/abs/2512.14982](https://arxiv.org/abs/2512.14982)
> **Authors:** Yaniv Leviathan, Matan Kalman, Yossi Matias (Google Research)
> **Goal:** Reproduce the prompt repetition effect on small, open-source LLMs you can run for free on Google Colab (T4 GPU, 16 GB VRAM).

---

## 1. Background & Hypothesis

The paper shows that simply **repeating the user prompt** within a single request improves accuracy on benchmarks — without increasing output tokens or latency. The key insight is that transformers are causal (left-to-right): the second copy of the prompt can fully attend to the first, giving the model a richer, quasi-bidirectional understanding before it starts generating.

**Your hypothesis to test:** Does prompt repetition also improve small (0.5B–3B) open-source LLMs on standard benchmarks, and does the effect scale with model size?

---

## 2. Hardware & Environment

| Resource | Spec |
|---|---|
| **Platform** | Google Colab (free tier or Pro) |
| **GPU** | NVIDIA T4 (16 GB VRAM) — free tier |
| **RAM** | ~12.7 GB system RAM (free), ~51 GB (Pro) |
| **Disk** | ~100 GB |
| **Runtime** | Python 3.10+, CUDA 12.x |

**Tip:** If you have Colab Pro, request an **A100 (40 GB)** for faster evals and the ability to test 7B models.

---

## 3. Models to Test

Use **Unsloth's pre-quantized 4-bit models** from HuggingFace — they download faster and fit comfortably on a T4.

| Model | Size | HuggingFace ID | VRAM (4-bit) | Notes |
|---|---|---|---|---|
| Qwen2.5 0.5B Instruct | 0.5B | `unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit` | ~1.5 GB | Tiny baseline |
| Qwen2.5 1.5B Instruct | 1.5B | `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit` | ~3 GB | Sweet spot |
| Qwen2.5 3B Instruct | 3B | `unsloth/Qwen2.5-3B-Instruct-unsloth-bnb-4bit` | ~4 GB | Good balance |
| Llama 3.2 1B Instruct | 1B | `unsloth/Llama-3.2-1B-Instruct-bnb-4bit` | ~2 GB | Cross-family comparison |
| Llama 3.2 3B Instruct | 3B | `unsloth/Llama-3.2-3B-Instruct-bnb-4bit` | ~4 GB | Cross-family comparison |
| Gemma 2 2B Instruct | 2B | `unsloth/gemma-2-2b-it-bnb-4bit` | ~3 GB | Google model family |

> **Why these?** They span 0.5B–3B params, represent 3 different model families, all fit on a free T4, and Unsloth's 4-bit quants have minimal accuracy loss.

---

## 4. Benchmarks

Matching the paper's benchmarks (adapted for feasibility on small models):

| Benchmark | Dataset ID (lm-eval-harness) | Type | Samples | Why |
|---|---|---|---|---|
| **ARC Challenge** | `arc_challenge` | Multiple-choice (science) | 1,119 | Used in the paper |
| **OpenBookQA** | `openbookqa` | Multiple-choice (science) | 500 | Used in the paper |
| **MMLU (subset)** | `mmlu` or `mmlu_flan_n_shot_generative` | Multiple-choice (57 subjects) | ~14K (use `--limit 0.1` for 10%) | Used in the paper (MMLU-Pro) |
| **GSM8K** | `gsm8k` | Math word problems | 1,319 | Used in the paper |
| **HellaSwag** | `hellaswag` | Sentence completion | 10K (use `--limit 0.1`) | Popular complementary benchmark |
| **Custom: NameIndex** | Write your own (see Section 7) | Positional retrieval | 150 | Paper's custom task |

> **Time-saving tip:** Use `--limit 0.1` or `--limit 0.2` on large benchmarks during development. Run full eval only for final results.

---

## 5. Prompt Repetition Strategy

The paper tests three variants. Implement all three:

### Variant A: Baseline (No Repetition)
```
Q: {question}
(A) {option_a} (B) {option_b} (C) {option_c} (D) {option_d}
A:
```

### Variant B: Prompt Repetition (×2)
```
Q: {question}
(A) {option_a} (B) {option_b} (C) {option_c} (D) {option_d}

Q: {question}
(A) {option_a} (B) {option_b} (C) {option_c} (D) {option_d}
A:
```

### Variant C: Prompt Repetition (×3)
```
Q: {question}
(A) ... (B) ... (C) ... (D) ...

Q: {question}
(A) ... (B) ... (C) ... (D) ...

Q: {question}
(A) ... (B) ... (C) ... (D) ...
A:
```

### Variant D: Options-First (paper's additional test)
```
(A) {option_a} (B) {option_b} (C) {option_c} (D) {option_d}
Q: {question}
A:
```
With repetition:
```
(A) {option_a} (B) {option_b} (C) {option_c} (D) {option_d}
Q: {question}

(A) {option_a} (B) {option_b} (C) {option_c} (D) {option_d}
Q: {question}
A:
```

**Important settings:**
- `temperature = 0` (greedy decoding) — ensures deterministic outputs for fair comparison
- `max_new_tokens = 256` (or appropriate for the benchmark)

---

## 6. Tools & Libraries

### 6.1 Core Stack

```bash
# Install everything in Colab
!pip install unsloth
!pip install lm-eval          # EleutherAI's lm-evaluation-harness
!pip install datasets transformers accelerate
!pip install scipy             # For McNemar's test (statistical significance)
!pip install matplotlib seaborn pandas  # For plotting results
```

### 6.2 Tool Roles

| Tool | Purpose | Link |
|---|---|---|
| **Unsloth** | Fast model loading with 4-bit quant, 2x faster inference | [unsloth.ai](https://unsloth.ai) |
| **lm-evaluation-harness** | Standardized benchmark evaluation (ARC, MMLU, GSM8K, etc.) | [GitHub](https://github.com/EleutherAI/lm-evaluation-harness) |
| **HuggingFace Transformers** | Model & tokenizer loading, generation | [HF Docs](https://huggingface.co/docs/transformers) |
| **HuggingFace Datasets** | Load benchmark datasets directly | [HF Datasets](https://huggingface.co/docs/datasets) |
| **scipy.stats** | McNemar's test for statistical significance (same as paper) | Built-in |

### 6.3 Why This Stack (and Not Reinventing the Wheel)

- **Unsloth** handles 4-bit quantization, kernel optimizations, and fast loading — no need to manually set up bitsandbytes/GPTQ.
- **lm-evaluation-harness** already has ARC, OpenBookQA, MMLU, GSM8K, HellaSwag implemented with proper prompting and scoring. You just need to modify the prompt templates for the repetition variant.
- For the **custom NameIndex benchmark**, you'll write a simple Python eval loop (not worth a full harness integration).

---

## 7. Step-by-Step Execution Plan

### Phase 1: Setup & Validation (~30 min)

```python
# Cell 1: Install
!pip install unsloth lm-eval datasets scipy matplotlib seaborn pandas

# Cell 2: Load a model and verify it works
from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
    max_seq_length=2048,
    dtype=None,        # Auto-detect
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)

# Cell 3: Quick sanity check
inputs = tokenizer("Q: What is 2+2?\nA:", return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=10, temperature=0.0)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### Phase 2: Baseline Evaluation (~1-2 hours per model)

Run standard lm-evaluation-harness benchmarks:

```bash
!lm_eval --model hf \
    --model_args pretrained=unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit,trust_remote_code=True \
    --tasks arc_challenge,openbookqa,hellaswag \
    --device cuda:0 \
    --batch_size 8 \
    --output_path ./results/baseline/qwen2.5-1.5b \
    --log_samples
```

> Repeat for each model. This gives you the **baseline** (Variant A).

### Phase 3: Custom Prompt Repetition Evaluation (~2-3 hours per model)

Since lm-evaluation-harness doesn't natively support prompt repetition, you have two options:

**Option A (Recommended): Write a custom eval script**

```python
import json
from datasets import load_dataset
from tqdm import tqdm

def evaluate_with_repetition(model, tokenizer, dataset_name, repetitions=2):
    """Evaluate a model with prompt repetition on a multiple-choice benchmark."""

    if dataset_name == "arc_challenge":
        dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    elif dataset_name == "openbookqa":
        dataset = load_dataset("allenai/openbookqa", "main", split="test")

    correct_baseline = []
    correct_repeated = []

    for item in tqdm(dataset):
        question = item["question"]  # Adapt field names per dataset
        choices = item["choices"]
        answer = item["answerKey"]

        # Format the prompt
        choice_str = " ".join(
            [f"({label}) {text}"
             for label, text in zip(choices["label"], choices["text"])]
        )

        # --- Baseline prompt ---
        baseline_prompt = f"Q: {question}\n{choice_str}\nA:"

        # --- Repeated prompt ---
        single = f"Q: {question}\n{choice_str}\n"
        repeated_prompt = (single * repetitions) + "A:"

        # Generate for both
        for prompt, results_list in [
            (baseline_prompt, correct_baseline),
            (repeated_prompt, correct_repeated),
        ]:
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=5,
                    temperature=0.0,
                    do_sample=False,
                )
            response = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            ).strip()

            # Extract answer letter
            pred = response[0].upper() if response else ""
            # Handle (A) format
            if pred == "(":
                pred = response[1].upper() if len(response) > 1 else ""
            results_list.append(1 if pred == answer else 0)

    return correct_baseline, correct_repeated
```

**Option B: Fork lm-evaluation-harness and modify prompt templates**

Edit the YAML task configs to duplicate the `doc_to_text` field. More maintainable but requires deeper knowledge of the harness.

### Phase 4: Custom NameIndex Benchmark (Paper's Key Demo)

The paper's NameIndex task shows the most dramatic improvement (21% → 97%). Replicate it:

```python
import random
import string

def generate_name_index_dataset(n_samples=150, list_length=50):
    """
    Generate a dataset where the model must find the name at position i
    in a list of N random names.
    """
    samples = []
    for _ in range(n_samples):
        names = [
            ''.join(random.choices(string.ascii_uppercase, k=1))
            + ''.join(random.choices(string.ascii_lowercase, k=random.randint(3, 8)))
            for _ in range(list_length)
        ]
        idx = random.randint(0, list_length - 1)
        prompt = (
            f"Here is a list of names:\n"
            + ", ".join(names)
            + f"\n\nWhat is the name at position {idx + 1}?"
        )
        samples.append({
            "prompt": prompt,
            "answer": names[idx],
            "index": idx + 1,
        })
    return samples

# Evaluate
dataset = generate_name_index_dataset()
for item in dataset:
    baseline_prompt = item["prompt"] + "\nAnswer:"
    repeated_prompt = item["prompt"] + "\n\n" + item["prompt"] + "\nAnswer:"
    # ... generate and compare
```

### Phase 5: Statistical Significance — McNemar's Test

The paper uses McNemar's test (p < 0.1). Replicate this:

```python
from scipy.stats import chi2

def mcnemar_test(baseline_correct, repeated_correct):
    """
    McNemar's test comparing paired binary outcomes.
    baseline_correct: list of 0/1 per sample
    repeated_correct: list of 0/1 per sample
    """
    # Count discordant pairs
    b = sum(1 for bl, rp in zip(baseline_correct, repeated_correct)
            if bl == 1 and rp == 0)  # baseline right, repeated wrong
    c = sum(1 for bl, rp in zip(baseline_correct, repeated_correct)
            if bl == 0 and rp == 1)  # baseline wrong, repeated right

    # McNemar's statistic (with continuity correction)
    if b + c == 0:
        return 1.0  # No difference
    chi2_stat = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - chi2.cdf(chi2_stat, df=1)

    return p_value, {"b (base✓ rep✗)": b, "c (base✗ rep✓)": c}
```

### Phase 6: Measure Response Length & Latency

The paper shows prompt repetition doesn't increase output length or latency. Verify:

```python
import time

def measure_generation(model, tokenizer, prompt, max_new_tokens=256):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    generated_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
    return {
        "output_tokens": generated_tokens,
        "latency_seconds": elapsed,
        "tokens_per_second": generated_tokens / elapsed if elapsed > 0 else 0,
    }
```

### Phase 7: Visualization & Results

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Structure: list of dicts
# {"model": ..., "benchmark": ..., "variant": "baseline"/"repeated", "accuracy": ..., "p_value": ...}

results_df = pd.DataFrame(all_results)

# Bar chart comparing baseline vs repeated per model × benchmark
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for ax, bench in zip(axes.flat, benchmarks):
    subset = results_df[results_df["benchmark"] == bench]
    subset.pivot(index="model", columns="variant", values="accuracy").plot(
        kind="bar", ax=ax, title=bench
    )
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig("prompt_repetition_results.png", dpi=150)
plt.show()
```

---

## 8. Experiment Matrix (Total Runs)

| | Qwen 0.5B | Qwen 1.5B | Qwen 3B | Llama 1B | Llama 3B | Gemma 2B |
|---|---|---|---|---|---|---|
| ARC (baseline) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ARC (×2 repeat) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| OpenBookQA (baseline) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| OpenBookQA (×2 repeat) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| GSM8K (baseline) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| GSM8K (×2 repeat) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| NameIndex (baseline) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| NameIndex (×2 repeat) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

**Total: 48 evaluation runs** (6 models × 4 benchmarks × 2 variants)

Add ×3 repetition and options-first variants as stretch goals → up to **96 runs**.

---

## 9. Time Estimates (Free Colab T4)

| Task | Est. Time |
|---|---|
| Setup & installs | 10 min |
| Load each model (first time) | 2-5 min |
| ARC eval per model per variant | ~10-15 min |
| OpenBookQA eval per model per variant | ~5-8 min |
| GSM8K eval per model per variant | ~15-20 min |
| NameIndex eval per model per variant | ~5 min |
| **Total for 48 runs** | **~8-12 hours** |

> **Pro tip:** Run evaluations across multiple Colab sessions (one per model family). Save intermediate results to Google Drive.

### Saving/Resuming Progress

```python
from google.colab import drive
drive.mount('/content/drive')

# Save results incrementally
results_df.to_csv("/content/drive/MyDrive/prompt_rep_results.csv", index=False)
```

---

## 10. Key Questions Your Experiment Will Answer

1. **Does prompt repetition help small models too?** (The paper only tested large API models: Gemini, GPT-4o, Claude, DeepSeek)
2. **Does the effect scale with model size?** (Compare 0.5B vs 1.5B vs 3B)
3. **Is it model-family dependent?** (Qwen vs Llama vs Gemma)
4. **Is NameIndex still the most dramatic improvement?** (It went 21% → 97% in the paper)
5. **Does ×3 repetition help more than ×2?** (Paper found diminishing returns)
6. **Are there cases where repetition hurts?** (The paper found 0 losses out of 70 pairs, but small models might behave differently)

---

## 11. Potential Pitfalls & Mitigations

| Pitfall | Mitigation |
|---|---|
| Context window overflow with repeated prompts | Qwen2.5 supports up to 32K tokens; ARC questions are short. Monitor input length. |
| 4-bit quantization masking the effect | Run one model in 16-bit as a control (Qwen 0.5B fits in 16-bit on T4). |
| Colab session timeouts | Save results to Google Drive after each benchmark. Use `--limit` for iterative dev. |
| Different chat templates per model family | Use each model's native `apply_chat_template` for baseline; for repetition, repeat the user message content inside the template. |
| Greedy decoding not being truly deterministic with quantization | Run each test 3 times and report majority vote to control for stochasticity. |

---

## 12. Stretch Goals

- **Prompt Repetition + Chain-of-Thought:** Add "Let's think step by step" after the repeated prompt. The paper found this was neutral-to-slightly-positive.
- **Verbose Repetition:** Instead of exact repetition, rephrase the question. The paper tested this ("Prompt Repetition Verbose") and found it also helps.
- **Fine-tune a model WITH repetition in training data:** Use Unsloth to SFT a small model where training examples include repeated prompts. Does it learn to "expect" repetition?
- **Attention visualization:** Use `model.generate(..., output_attentions=True)` to visualize which tokens the model attends to in the second copy vs the first. This could provide mechanistic insight.

---

## 13. Directory Structure

```
prompt-repetition-experiment/
├── notebooks/
│   ├── 01_setup_and_baseline.ipynb
│   ├── 02_prompt_repetition_eval.ipynb
│   ├── 03_nameindex_custom_benchmark.ipynb
│   ├── 04_analysis_and_plots.ipynb
│   └── 05_stretch_goals.ipynb
├── src/
│   ├── eval_utils.py          # Evaluation functions
│   ├── prompt_templates.py     # Baseline & repeated prompt builders
│   ├── nameindex.py            # Custom NameIndex benchmark
│   └── stats.py                # McNemar's test & analysis
├── results/
│   ├── baseline/
│   └── repeated/
├── plots/
└── README.md
```

---

## 14. References & Resources

| Resource | Link |
|---|---|
| Original Paper | [arxiv.org/abs/2512.14982](https://arxiv.org/abs/2512.14982) |
| Unsloth GitHub | [github.com/unslothai/unsloth](https://github.com/unslothai/unsloth) |
| Unsloth Colab Notebooks | [github.com/unslothai/notebooks](https://github.com/unslothai/notebooks) |
| lm-evaluation-harness | [github.com/EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) |
| Unsloth Model Catalog | [unsloth.ai/docs/get-started/unsloth-model-catalog](https://unsloth.ai/docs/get-started/unsloth-model-catalog) |
| HuggingFace Qwen2.5 4-bit models | [huggingface.co/unsloth](https://huggingface.co/unsloth) |
| Re-Reading Improves Reasoning (related work) | [arxiv.org/abs/2309.06275](https://arxiv.org/abs/2309.06275) |
| Repetition Improves Embeddings (related work) | Referenced in the paper |