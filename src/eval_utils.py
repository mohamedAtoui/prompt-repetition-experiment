"""Core evaluation loop — load dataset, generate with model, extract answer, score.

Supports ARC-Challenge, OpenBookQA, GSM8K, and HellaSwag.
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING

import pandas as pd
import torch
from datasets import load_dataset
from tqdm import tqdm

from .config import BENCHMARKS, GENERATION_DEFAULTS
from .prompt_templates import (
    build_gsm8k_prompt,
    build_hellaswag_prompt,
    build_mc_prompt,
)

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

# ── Answer extraction ────────────────────────────────────────────────────

_LETTER_RE = re.compile(r"\(?([A-Da-d])\)?")
_NUMBER_RE = re.compile(r"####\s*([\d,]+(?:\.\d+)?)")
_PLAIN_NUMBER_RE = re.compile(r"([\d,]+(?:\.\d+)?)")


def extract_mc_answer(text: str) -> str:
    """Extract a single letter answer (A-D) from generated text."""
    text = text.strip()
    if not text:
        return ""
    m = _LETTER_RE.search(text)
    if m:
        return m.group(1).upper()
    # Fallback: first character
    c = text[0].upper()
    return c if c in "ABCD" else ""


def extract_gsm8k_answer(text: str) -> str:
    """Extract the numeric answer from a GSM8K response.

    Looks for ``#### <number>`` first, then falls back to last number.
    """
    text = text.strip()
    m = _NUMBER_RE.search(text)
    if m:
        return m.group(1).replace(",", "")
    # Fallback: last number in text
    numbers = _PLAIN_NUMBER_RE.findall(text)
    if numbers:
        return numbers[-1].replace(",", "")
    return ""


# ── Dataset loading ──────────────────────────────────────────────────────

def _load_benchmark(name: str, *, limit: int | None = None):
    """Load a benchmark dataset, optionally truncated to *limit* samples."""
    cfg = BENCHMARKS[name]
    if cfg["subset"]:
        ds = load_dataset(cfg["dataset"], cfg["subset"], split=cfg["split"])
    else:
        ds = load_dataset(cfg["dataset"], split=cfg["split"])
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return ds


# ── Single-sample generation ─────────────────────────────────────────────

def _generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    max_new_tokens: int,
) -> tuple[str, float, int]:
    """Generate from *prompt* and return (decoded_output, latency_s, n_output_tokens)."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            **GENERATION_DEFAULTS,
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    output_tokens = out.shape[1] - input_len
    decoded = tokenizer.decode(out[0][input_len:], skip_special_tokens=True)
    return decoded, elapsed, output_tokens


# ── Batched generation ───────────────────────────────────────────────────

def _generate_batch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    max_new_tokens: int,
) -> list[tuple[str, float, int]]:
    """Generate from a batch of prompts using left-padding.

    Returns a list of (decoded_output, latency_s, n_output_tokens) per prompt.
    Latency is the total batch time divided equally across prompts.
    """
    # Causal LMs need left-padding so that generated tokens are aligned on the right
    orig_padding_side = tokenizer.padding_side
    orig_pad_token = tokenizer.pad_token
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    input_lens = inputs["attention_mask"].sum(dim=1).tolist()

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            **GENERATION_DEFAULTS,
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # Restore original tokenizer settings
    tokenizer.padding_side = orig_padding_side
    tokenizer.pad_token = orig_pad_token

    per_sample_latency = elapsed / len(prompts)
    results = []
    for i, input_len in enumerate(input_lens):
        output_tokens = out[i].shape[0] - inputs["input_ids"].shape[1]
        # Only decode from the end of the actual (non-padded) input
        decoded = tokenizer.decode(
            out[i][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        results.append((decoded, per_sample_latency, max(0, output_tokens)))
    return results


# ── Benchmark-specific iterators ─────────────────────────────────────────

def _iter_arc_openbookqa(dataset, variant: str):
    for item in dataset:
        question = item["question"]
        labels = item["choices"]["label"]
        texts = item["choices"]["text"]
        gold = item["answerKey"]
        prompt = build_mc_prompt(question, labels, texts, variant=variant)
        yield prompt, gold, "mc"


def _iter_gsm8k(dataset, variant: str):
    for item in dataset:
        question = item["question"]
        # Gold answer: after "####" in the answer string
        raw_answer = item["answer"]
        m = _NUMBER_RE.search(raw_answer)
        gold = m.group(1).replace(",", "") if m else ""
        prompt = build_gsm8k_prompt(question, variant=variant)
        yield prompt, gold, "gsm8k"


def _iter_hellaswag(dataset, variant: str):
    for item in dataset:
        context = item["ctx"]
        endings = item["endings"]
        gold_idx = int(item["label"])
        gold = chr(65 + gold_idx)  # 0 -> A, 1 -> B, ...
        prompt = build_hellaswag_prompt(context, endings, variant=variant)
        yield prompt, gold, "mc"


_ITER_MAP = {
    "arc_challenge": _iter_arc_openbookqa,
    "openbookqa": _iter_arc_openbookqa,
    "gsm8k": _iter_gsm8k,
    "hellaswag": _iter_hellaswag,
}

# ── Main evaluation function ─────────────────────────────────────────────

def evaluate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    benchmark: str,
    variant: str = "baseline",
    *,
    limit: int | None = None,
    use_chat_template: bool = False,
    batch_size: int = 1,
) -> pd.DataFrame:
    """Run evaluation and return per-sample results as a DataFrame.

    Parameters
    ----------
    model, tokenizer : HF model/tokenizer pair (already on GPU).
    benchmark : one of "arc_challenge", "openbookqa", "gsm8k", "hellaswag".
    variant : prompt variant — see ``prompt_templates.py``.
    limit : optional cap on number of samples to evaluate.
    use_chat_template : if True, wrap the raw prompt with the tokenizer's
        chat template before generation.
    batch_size : number of prompts to generate in parallel (default=1 for
        backward compat, increase on A100 for throughput).

    Returns
    -------
    pd.DataFrame with columns:
        benchmark, variant, idx, gold, pred, correct,
        latency_s, output_tokens, raw_output
    """
    cfg = BENCHMARKS[benchmark]
    ds = _load_benchmark(benchmark, limit=limit)
    iterator = _ITER_MAP[benchmark]

    # Collect all samples first so we can batch them
    samples: list[tuple[int, str, str, str]] = []
    for idx, (prompt, gold, task_type) in enumerate(iterator(ds, variant)):
        if use_chat_template:
            from .prompt_templates import wrap_with_chat_template
            prompt = wrap_with_chat_template(prompt, tokenizer)
        samples.append((idx, prompt, gold, task_type))

    rows: list[dict] = []

    if batch_size <= 1:
        # Single-sample path (backward compat)
        for idx, prompt, gold, task_type in tqdm(
            samples, desc=f"{benchmark}/{variant}"
        ):
            raw, latency, n_tok = _generate(
                model, tokenizer, prompt, cfg["max_new_tokens"]
            )
            if task_type == "mc":
                pred = extract_mc_answer(raw)
            else:
                pred = extract_gsm8k_answer(raw)
            rows.append(
                {
                    "benchmark": benchmark,
                    "variant": variant,
                    "idx": idx,
                    "gold": gold,
                    "pred": pred,
                    "correct": int(pred == gold),
                    "latency_s": latency,
                    "output_tokens": n_tok,
                    "raw_output": raw,
                }
            )
    else:
        # Batched path
        pbar = tqdm(total=len(samples), desc=f"{benchmark}/{variant}")
        for batch_start in range(0, len(samples), batch_size):
            batch = samples[batch_start : batch_start + batch_size]
            prompts = [s[1] for s in batch]

            gen_results = _generate_batch(
                model, tokenizer, prompts, cfg["max_new_tokens"]
            )

            for (idx, _prompt, gold, task_type), (raw, latency, n_tok) in zip(
                batch, gen_results
            ):
                if task_type == "mc":
                    pred = extract_mc_answer(raw)
                else:
                    pred = extract_gsm8k_answer(raw)
                rows.append(
                    {
                        "benchmark": benchmark,
                        "variant": variant,
                        "idx": idx,
                        "gold": gold,
                        "pred": pred,
                        "correct": int(pred == gold),
                        "latency_s": latency,
                        "output_tokens": n_tok,
                        "raw_output": raw,
                    }
                )
            pbar.update(len(batch))
        pbar.close()

    return pd.DataFrame(rows)


def accuracy(df: pd.DataFrame) -> float:
    """Compute accuracy from an evaluation DataFrame."""
    return df["correct"].mean()
