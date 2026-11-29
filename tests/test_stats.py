import pandas as pd
import pytest
from src.answers import extract_mc_answer
from src.stats import mcnemar_test, compare_variants, holm_adjust
from src.protocol import freeze, select_frozen


def frame(ids, gold=None):
    return pd.DataFrame({"idx": ids, "correct": [1] * len(ids),
                         "gold": gold or ["A"] * len(ids)})


@pytest.mark.parametrize("text,expected", [("The answer is B.", "B"),
    ("The correct answer is (", ""), (" Building design is", ""),
    ("C. explanation", "C"), ("(D)", "D"), ("", "")])
def test_parser(text, expected):
    assert extract_mc_answer(text) == expected


def test_exact_mcnemar():
    result = mcnemar_test([0] * 6, [1] * 6)
    assert result["p_value"] == 0.03125
    assert result["method"] == "exact_binomial"
    assert mcnemar_test([1], [1])["p_value"] == 1


@pytest.mark.parametrize("other", [frame([1, 2]), frame([0, 0]), frame([0, 1], ["B", "A"])])
def test_reject_bad_pairs(other):
    with pytest.raises(ValueError):
        compare_variants(frame([0, 1]), other)


def test_reordered_pairs_and_holm():
    assert compare_variants(frame([0, 1]), frame([1, 0]))["n"] == 2
    assert holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_frozen_selection_checks_content():
    rows = [{"id": i, "question": str(i)} for i in range(20)]
    manifest = freeze(rows, dataset="fixture", dataset_revision="abc", model_revision="def", sample_size=10)
    assert select_frozen(rows, manifest) == select_frozen(list(reversed(rows)), manifest)
    with pytest.raises(ValueError):
        select_frozen([], manifest)
