"""The evaluation's scoring maths: the reported numbers are only as good as these."""

from scripts.evaluate import bootstrap_ci, classification, macro_f1, wilson


def test_wilson_matches_known_values():
    # 84/100 -> (0.7564, 0.8983) by the standard Wilson formula
    lo, hi = wilson(84, 100)
    assert abs(lo - 0.7564) < 1e-3 and abs(hi - 0.8983) < 1e-3
    assert wilson(0, 0) == (0.0, 0.0)
    lo, hi = wilson(10, 10)  # stays inside [0, 1] at the edge
    assert 0.0 < lo < 1.0 and abs(hi - 1.0) < 1e-9


def test_classification_counts_and_macro_f1():
    pairs = [
        ("positive", "positive"),
        ("positive", "negative"),
        ("negative", "negative"),
        ("neutral", "positive"),
    ]
    r = classification(pairs)
    assert r["accuracy"] == 0.5
    assert r["confusion_gold_by_predicted"]["neutral"]["positive"] == 1
    assert r["per_class"]["negative"]["precision"] == 0.5
    assert r["per_class"]["negative"]["recall"] == 1.0
    assert r["per_class"]["neutral"]["f1"] == 0.0
    # F1: positive 0.5, negative 2/3, neutral 0 -> mean 0.3889
    assert abs(macro_f1(pairs) - (0.5 + 2 / 3 + 0) / 3) < 1e-9


def test_a_classifier_that_never_predicts_neutral_scores_zero_there():
    pairs = [("neutral", "positive")] * 3 + [("positive", "positive")] * 7
    r = classification(pairs)
    assert r["per_class"]["neutral"]["recall"] == 0.0
    assert r["accuracy"] == 0.7


def test_bootstrap_is_seeded_and_brackets_the_mean():
    xs = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] * 4
    a = bootstrap_ci(xs, lambda v: sum(v) / len(v), n=2000)
    b = bootstrap_ci(xs, lambda v: sum(v) / len(v), n=2000)
    assert a == b
    assert a[0] < 0.5 < a[1]
