# Evaluation protocol

For new experiments, freeze alpha at 0.05 and apply Holm correction to the entire
planned model × benchmark × nonbaseline-variant family. Declare the family in a
saved configuration before inference. Do not select a favourable threshold after
seeing results. Archived results are reanalysed retrospectively, not preregistered.

1. Export the chosen dataset split to a JSON array, recording its exact revision.
2. Freeze 500 examples (or the whole split if smaller) using `src.protocol.freeze`.
   It hashes canonical record content and samples deterministically with seed 2026.
3. Load the model at an exact revision. Keep decoding, batching, maximum output
   length, chat-template use, hardware, and precision fixed across variants.
4. Run each variant through `evaluate` with the same manifest, dataset revision,
   and model revision. Persist all per-example rows before calculating summaries.
5. Call `compare_variants` once per benchmark/model/variant pair, then `holm_adjust`
   on the full p-value family. Report both raw and adjusted p-values, denominators,
   accuracy, invalid answers, input/output tokens, and latency accounting.

```python
from src.protocol import freeze
from src.eval_utils import evaluate

manifest = freeze(records, dataset="arc_challenge", dataset_revision=dataset_sha,
                  model_revision=model_sha, sample_size=500)
results = evaluate(model, tokenizer, "arc_challenge", "repeat_x2",
                   manifest=manifest, dataset_revision=dataset_sha,
                   model_revision=model_sha, batch_size=1)
results.to_csv("repeat_x2.csv", index=False)
```

`records` must contain the full dataset rows from that revision. Load the model
with `revision=model_sha` before calling the evaluator; the evaluator also checks
its config commit when exposed by the model object. Save the manifest and hardware
configuration beside results. Freeze sampling before making paid or GPU calls.

## Historical artifacts

Raw files were recovered from the local project's ignored `results/repeated/`
directory without editing the originals. `provenance.json` records their SHA-256
checksums. Exact model and dataset commits were not recorded and remain unknown.
Old summaries remain in `raw/` as historical records and are superseded by
`corrected-comparisons.json`.

The old multiple-choice parser searched for any A–D character in generated text.
The corrected parser accepts a leading isolated choice or an explicit answer
phrase. Empty/invalid responses remain incorrect in the all-case denominator.
Responses were often truncated at five output tokens; rescoring does not repair
that generation limit. NameIndex uses its original case-insensitive name parser.

McNemar uses the two-sided exact binomial test when fewer than 25 pairs disagree,
and continuity-corrected chi-square otherwise. ID mismatches, duplicates, differing
gold labels, or mixed benchmarks fail rather than silently pairing unrelated rows.
Historical pairs use positional `idx`; future pairs use content-based `example_id`.

The eight archived comparisons are the available ARC/OpenBookQA ×2, ×3,
options-first variants, plus NameIndex ×2 and ×3. Correction is retrospective.
No larger run, input-token estimate, missing revision, or independent replication
has been invented to fill gaps in the original evidence.
