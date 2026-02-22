"""Custom NameIndex benchmark — replicates the paper's key demo task.

The model must identify the name at a given position in a list of random names.
The paper showed the most dramatic improvement on this task (21% -> 97%).
"""

from __future__ import annotations

import random
import string
import time
from typing import TYPE_CHECKING

import pandas as pd
import torch
from tqdm import tqdm

from .config import GENERATION_DEFAULTS

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


def generate_dataset(
    n_samples: int = 150,
    list_length: int = 50,
    *,
    seed: int = 42,
) -> list[dict]:
    """Generate a NameIndex dataset.

    Each sample contains:
      - ``names``: list of random names
      - ``index``: 1-based position to query
      - ``answer``: the name at that position
      - ``prompt``: the raw (un-repeated) prompt text

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    list_length : int
        Number of names in each list.
    seed : int
        Random seed for reproducibility.
    """
    rng = random.Random(seed)
    samples = []

    for _ in range(n_samples):
        names = [
            rng.choice(string.ascii_uppercase)
            + "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 8)))
            for _ in range(list_length)
        ]
        idx = rng.randint(0, list_length - 1)
        prompt = (
            f"Here is a list of names:\n"
            + ", ".join(names)
            + f"\n\nWhat is the name at position {idx + 1}?"
        )
        samples.append(
            {
                "names": names,
                "index": idx + 1,
                "answer": names[idx],
                "prompt": prompt,
            }
        )

    return samples


def build_nameindex_prompt(
    raw_prompt: str,
    *,
    variant: str = "baseline",
) -> str:
    """Wrap a raw NameIndex prompt with the repetition variant.

    Parameters
    ----------
    raw_prompt : str
        The prompt text from ``generate_dataset()``.
    variant : str
        "baseline", "repeat_x2", or "repeat_x3".
    """
    if variant == "baseline":
        return raw_prompt + "\nAnswer:"

    if variant == "repeat_x2":
        return raw_prompt + "\n\n" + raw_prompt + "\nAnswer:"

    if variant == "repeat_x3":
        return raw_prompt + "\n\n" + raw_prompt + "\n\n" + raw_prompt + "\nAnswer:"

    raise ValueError(f"Unknown variant: {variant!r}")


def _generate_batch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    max_new_tokens: int = 20,
) -> list[tuple[str, float, int]]:
    """Generate from a batch of prompts using left-padding.

    Returns a list of (decoded_output, latency_s, n_output_tokens) per prompt.
    """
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

    tokenizer.padding_side = orig_padding_side
    tokenizer.pad_token = orig_pad_token

    per_sample_latency = elapsed / len(prompts)
    results = []
    for i, input_len in enumerate(input_lens):
        output_tokens = out[i].shape[0] - inputs["input_ids"].shape[1]
        decoded = tokenizer.decode(
            out[i][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        results.append((decoded, per_sample_latency, max(0, output_tokens)))
    return results


def evaluate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    variant: str = "baseline",
    *,
    n_samples: int = 150,
    list_length: int = 50,
    seed: int = 42,
    use_chat_template: bool = False,
    batch_size: int = 1,
) -> pd.DataFrame:
    """Run the NameIndex benchmark and return per-sample results.

    Parameters
    ----------
    batch_size : number of prompts to generate in parallel (default=1).

    Returns a DataFrame with columns:
        benchmark, variant, idx, gold, pred, correct,
        latency_s, output_tokens, raw_output, list_length, query_index
    """
    dataset = generate_dataset(n_samples, list_length, seed=seed)

    # Build all prompts upfront
    all_prompts: list[str] = []
    for sample in dataset:
        prompt = build_nameindex_prompt(sample["prompt"], variant=variant)
        if use_chat_template:
            from .prompt_templates import wrap_with_chat_template
            prompt = wrap_with_chat_template(prompt, tokenizer)
        all_prompts.append(prompt)

    rows: list[dict] = []

    if batch_size <= 1:
        # Single-sample path
        for i, (sample, prompt) in enumerate(
            tqdm(zip(dataset, all_prompts), total=len(dataset), desc=f"nameindex/{variant}")
        ):
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            input_len = inputs["input_ids"].shape[1]

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=20,
                    **GENERATION_DEFAULTS,
                )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            output_tokens = out.shape[1] - input_len
            raw = tokenizer.decode(out[0][input_len:], skip_special_tokens=True).strip()

            pred = raw.split()[0] if raw else ""
            pred_clean = pred.rstrip(".,;:!?")
            correct = int(pred_clean.lower() == sample["answer"].lower())

            rows.append(
                {
                    "benchmark": "nameindex",
                    "variant": variant,
                    "idx": i,
                    "gold": sample["answer"],
                    "pred": pred_clean,
                    "correct": correct,
                    "latency_s": elapsed,
                    "output_tokens": output_tokens,
                    "raw_output": raw,
                    "list_length": list_length,
                    "query_index": sample["index"],
                }
            )
    else:
        # Batched path
        pbar = tqdm(total=len(dataset), desc=f"nameindex/{variant}")
        for batch_start in range(0, len(dataset), batch_size):
            batch_end = min(batch_start + batch_size, len(dataset))
            batch_prompts = all_prompts[batch_start:batch_end]
            batch_samples = dataset[batch_start:batch_end]

            gen_results = _generate_batch(model, tokenizer, batch_prompts)

            for i, (sample, (raw, latency, n_tok)) in enumerate(
                zip(batch_samples, gen_results)
            ):
                pred = raw.split()[0] if raw else ""
                pred_clean = pred.rstrip(".,;:!?")
                correct = int(pred_clean.lower() == sample["answer"].lower())

                rows.append(
                    {
                        "benchmark": "nameindex",
                        "variant": variant,
                        "idx": batch_start + i,
                        "gold": sample["answer"],
                        "pred": pred_clean,
                        "correct": correct,
                        "latency_s": latency,
                        "output_tokens": n_tok,
                        "raw_output": raw,
                        "list_length": list_length,
                        "query_index": sample["index"],
                    }
                )
            pbar.update(len(batch_prompts))
        pbar.close()

    return pd.DataFrame(rows)
