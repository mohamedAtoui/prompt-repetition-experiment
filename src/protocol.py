"""Freeze a content-addressed evaluation sample before model inference."""
import hashlib
import json
import random
from pathlib import Path


def record_id(row: dict) -> str:
    encoded = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def freeze(records: list[dict], *, dataset: str, dataset_revision: str,
           model_revision: str, sample_size: int = 500, seed: int = 2026) -> dict:
    if not dataset_revision or not model_revision:
        raise ValueError("exact dataset and model revisions are required")
    if not 1 <= sample_size <= len(records):
        raise ValueError("sample size must fit the dataset")
    ids = [record_id(row) for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate dataset records")
    selected = random.Random(seed).sample(sorted(ids), sample_size)
    return {"schema_version": 1, "dataset": dataset, "dataset_revision": dataset_revision,
            "model_revision": model_revision, "seed": seed, "example_ids": selected,
            "alpha": 0.05, "multiplicity": "Holm across all predeclared comparisons",
            "variants": ["baseline", "repeat_x2", "repeat_x3", "options_first", "options_first_x2"]}


def select_frozen(records: list[dict], manifest: dict) -> list[dict]:
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported manifest version")
    selected = manifest["example_ids"]
    if len(selected) != len(set(selected)):
        raise ValueError("duplicate IDs in frozen manifest")
    lookup = {record_id(row): row for row in records}
    if any(identity not in lookup for identity in selected):
        raise ValueError("frozen sample missing or dataset content changed")
    return [lookup[identity] for identity in selected]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="JSON array of dataset records")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = freeze(json.loads(args.records.read_text()), dataset=args.dataset,
                      dataset_revision=args.dataset_revision, model_revision=args.model_revision,
                      sample_size=args.size)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n")
