"""Prompt builders for baseline and repeated prompt variants.

Supports:
  - Variant A: baseline (no repetition)
  - Variant B: prompt repeated x2
  - Variant C: prompt repeated x3
  - Variant D: options-first (with optional repetition)
  - Chat-template-aware wrappers
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

# ── Multiple-choice helpers ──────────────────────────────────────────────

def _format_choices(labels: list[str], texts: list[str]) -> str:
    """Format answer choices as '(A) text (B) text ...'."""
    return " ".join(f"({label}) {text}" for label, text in zip(labels, texts))


def build_mc_prompt(
    question: str,
    labels: list[str],
    texts: list[str],
    *,
    variant: str = "baseline",
) -> str:
    """Build a multiple-choice prompt for the given variant.

    Parameters
    ----------
    question : str
        The question stem.
    labels : list[str]
        Answer option labels, e.g. ["A", "B", "C", "D"].
    texts : list[str]
        Answer option texts corresponding to *labels*.
    variant : str
        One of "baseline", "repeat_x2", "repeat_x3",
        "options_first", "options_first_x2".
    """
    choice_str = _format_choices(labels, texts)

    if variant == "baseline":
        return f"Q: {question}\n{choice_str}\nA:"

    if variant == "repeat_x2":
        block = f"Q: {question}\n{choice_str}\n"
        return block + "\n" + block.rstrip("\n") + "\nA:"

    if variant == "repeat_x3":
        block = f"Q: {question}\n{choice_str}\n"
        return block + "\n" + block + "\n" + block.rstrip("\n") + "\nA:"

    if variant == "options_first":
        return f"{choice_str}\nQ: {question}\nA:"

    if variant == "options_first_x2":
        block = f"{choice_str}\nQ: {question}\n"
        return block + "\n" + block.rstrip("\n") + "\nA:"

    raise ValueError(f"Unknown variant: {variant!r}")


# ── GSM8K (math) helpers ─────────────────────────────────────────────────

def build_gsm8k_prompt(question: str, *, variant: str = "baseline") -> str:
    """Build a GSM8K prompt for the given variant."""
    if variant == "baseline":
        return f"Q: {question}\nA:"

    if variant == "repeat_x2":
        block = f"Q: {question}\n"
        return block + "\n" + block.rstrip("\n") + "\nA:"

    if variant == "repeat_x3":
        block = f"Q: {question}\n"
        return block + "\n" + block + "\n" + block.rstrip("\n") + "\nA:"

    # options_first variants don't apply to GSM8K; fall back to baseline
    if variant.startswith("options_first"):
        return f"Q: {question}\nA:"

    raise ValueError(f"Unknown variant: {variant!r}")


# ── HellaSwag helpers ────────────────────────────────────────────────────

def build_hellaswag_prompt(
    context: str,
    endings: list[str],
    *,
    variant: str = "baseline",
) -> str:
    """Build a HellaSwag prompt for the given variant."""
    endings_str = "\n".join(
        f"({chr(65 + i)}) {ending}" for i, ending in enumerate(endings)
    )

    if variant == "baseline":
        return f"{context}\n{endings_str}\nAnswer:"

    if variant == "repeat_x2":
        block = f"{context}\n{endings_str}\n"
        return block + "\n" + block.rstrip("\n") + "\nAnswer:"

    if variant == "repeat_x3":
        block = f"{context}\n{endings_str}\n"
        return block + "\n" + block + "\n" + block.rstrip("\n") + "\nAnswer:"

    if variant.startswith("options_first"):
        return f"{endings_str}\n{context}\nAnswer:"

    raise ValueError(f"Unknown variant: {variant!r}")


# ── Chat-template wrapper ───────────────────────────────────────────────

def wrap_with_chat_template(
    prompt: str,
    tokenizer: PreTrainedTokenizerBase,
    *,
    system_message: str | None = None,
) -> str:
    """Wrap a raw prompt string inside the model's chat template.

    The prompt is placed in a single ``user`` message. An optional system
    message can be prepended.
    """
    messages: list[dict[str, str]] = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": prompt})

    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
