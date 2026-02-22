"""Model registry and benchmark configuration constants."""

# ---------------------------------------------------------------------------
# Model registry
#
# Small models (≤3B) use full precision on A100 (load_in_4bit=False).
# Larger models (7B+) use 4-bit quantization to stay within VRAM budget.
# All models use max_seq_length=4096 (A100 has plenty of memory).
# batch_size is a recommended starting point per model; tune as needed.
# ---------------------------------------------------------------------------

MODELS = {
    "qwen2.5-0.5b": {
        "hf_id": "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit",
        "family": "qwen",
        "params": "0.5B",
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "batch_size": 32,
    },
    "qwen2.5-1.5b": {
        "hf_id": "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
        "family": "qwen",
        "params": "1.5B",
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "batch_size": 32,
    },
    "qwen2.5-3b": {
        "hf_id": "unsloth/Qwen2.5-3B-Instruct-unsloth-bnb-4bit",
        "family": "qwen",
        "params": "3B",
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "batch_size": 16,
    },
    "qwen2.5-7b": {
        "hf_id": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
        "family": "qwen",
        "params": "7B",
        "max_seq_length": 4096,
        "load_in_4bit": True,
        "batch_size": 8,
    },
    "llama3.2-1b": {
        "hf_id": "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
        "family": "llama",
        "params": "1B",
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "batch_size": 32,
    },
    "llama3.2-3b": {
        "hf_id": "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
        "family": "llama",
        "params": "3B",
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "batch_size": 16,
    },
    "llama3.1-8b": {
        "hf_id": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        "family": "llama",
        "params": "8B",
        "max_seq_length": 4096,
        "load_in_4bit": True,
        "batch_size": 8,
    },
    "gemma2-2b": {
        "hf_id": "unsloth/gemma-2-2b-it-bnb-4bit",
        "family": "gemma",
        "params": "2B",
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "batch_size": 16,
    },
    "gemma2-9b": {
        "hf_id": "unsloth/gemma-2-9b-it-bnb-4bit",
        "family": "gemma",
        "params": "9B",
        "max_seq_length": 4096,
        "load_in_4bit": True,
        "batch_size": 8,
    },
}

# ---------------------------------------------------------------------------
# Benchmark configurations
# ---------------------------------------------------------------------------

BENCHMARKS = {
    "arc_challenge": {
        "dataset": "allenai/ai2_arc",
        "subset": "ARC-Challenge",
        "split": "test",
        "type": "multiple_choice",
        "max_new_tokens": 5,
    },
    "openbookqa": {
        "dataset": "allenai/openbookqa",
        "subset": "main",
        "split": "test",
        "type": "multiple_choice",
        "max_new_tokens": 5,
    },
    "gsm8k": {
        "dataset": "openai/gsm8k",
        "subset": "main",
        "split": "test",
        "type": "math",
        "max_new_tokens": 256,
    },
    "hellaswag": {
        "dataset": "Rowan/hellaswag",
        "subset": None,
        "split": "validation",
        "type": "sentence_completion",
        "max_new_tokens": 5,
    },
}

# ---------------------------------------------------------------------------
# Generation defaults
# ---------------------------------------------------------------------------

GENERATION_DEFAULTS = {
    "temperature": 0.0,
    "do_sample": False,
    "use_cache": True,
}

# ---------------------------------------------------------------------------
# Prompt repetition variants
# ---------------------------------------------------------------------------

VARIANTS = ["baseline", "repeat_x2", "repeat_x3", "options_first", "options_first_x2"]
