"""Re-score archived raw responses and adjust the declared comparison family."""
from pathlib import Path
import json
import pandas as pd
from src.answers import extract_mc_answer
from src.stats import compare_variants, holm_adjust, ALPHA

root = Path(__file__).resolve().parents[1] / "artifacts/historical"
frames = {}
for path in sorted((root / "raw").glob("*.csv")):
    data = pd.read_csv(path, keep_default_na=False)
    if "raw_output" not in data or "idx" not in data:
        continue
    if data["benchmark"].iloc[0] != "nameindex":
        data["pred"] = data["raw_output"].map(extract_mc_answer)
        data["correct"] = (data["pred"] == data["gold"]).astype(int)
    frames[(data["benchmark"].iloc[0], data["variant"].iloc[0])] = data
comparisons = []
for (benchmark, variant), data in frames.items():
    if variant == "baseline":
        continue
    result = compare_variants(frames[(benchmark, "baseline")], data)
    comparisons.append({"benchmark": benchmark, "variant": variant, **result})
for result, adjusted in zip(comparisons, holm_adjust([r["p_value"] for r in comparisons])):
    result["holm_p_value"] = adjusted
    result["significant_after_holm"] = adjusted < ALPHA
(root / "corrected-comparisons.json").write_text(json.dumps(comparisons, indent=2) + "\n")
print(f"Wrote {len(comparisons)} comparisons; no model calls.")
