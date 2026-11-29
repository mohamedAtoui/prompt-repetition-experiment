# Prompt repetition experiments

Evaluate whether repeating a prompt changes the accuracy of small open language
models. The repository contains generation notebooks, paired statistical tests,
and archived per-example responses from an exploratory Qwen2.5-1.5B run.

**The original headline results were affected by answer extraction.** The old
parser matched A–D inside ordinary words. Raw responses are preserved, and the
[corrected analysis](artifacts/historical/corrected-comparisons.json) uses a
conservative parser, exact small-sample McNemar tests, and Holm correction.

## Reproduce the analysis

Python 3.10 or later; no GPU or model download is required.

```bash
pip install -e '.[dev]'
python -m pytest -q
PYTHONPATH=. python scripts/reanalyze.py
```

| Historical sample | Baseline | Repeat ×2 | Repeat ×3 |
|---|---:|---:|---:|
| ARC-Challenge, 50 examples | 8% | 26% | 16% |
| OpenBookQA, 50 examples | 22% | 24% | 22% |
| NameIndex, 150 examples | 2% | 6.7% | 8% |

These are retrospective parser-corrected results, not new model runs. After
Holm correction across eight archived comparisons, only NameIndex ×3 has
p < 0.05. They do not establish a general improvement from repetition.

## Run a new experiment

Install `.[gpu]` in a suitable CUDA environment. Freeze exact model/dataset
revisions and a content-addressed sample before inference:

```bash
python -m src.protocol records.json --dataset arc_challenge \
  --dataset-revision DATASET_COMMIT --model-revision MODEL_COMMIT \
  --size 500 --out manifest.json
```

Pass that manifest and the same revisions to `src.eval_utils.evaluate` for every
variant. The runner checks sample content, records IDs and input-token counts,
and returns per-example predictions, latency, and output tokens.
See [the protocol](docs/protocol.md) and the revised
[Colab notebook](notebooks/colab_full_run.ipynb).

## Limits and provenance

The archived run lacks exact model/dataset commits, input-token counts, and
content-based sample IDs. Positional IDs and matching gold labels can be checked;
complete pairing provenance cannot be recovered. Its batched latency is elapsed
batch time divided by batch size, not interactive response latency.

The remaining numbered notebooks are exploratory historical workflows. Use the
revised protocol for new comparisons. Larger frozen-sample results have not been
run or claimed.

## Files

- `src/` — prompts, generation, answer parsing, statistics, and sample freezing.
- `artifacts/historical/` — original CSVs, checksums, and corrected comparisons.
- `scripts/reanalyze.py` — offline regeneration of the published analysis.
- `tests/` — parser, pairing, statistics, and frozen-sample regressions.
- `notebooks/` — generation workflows.
