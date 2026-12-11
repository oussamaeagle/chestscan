import numpy as np
import pytest

from src.metrics import binary_report, bootstrap_auc_ci, select_threshold


def data(seed=0, n=2000):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p = np.clip(0.3 * y + rng.normal(0.35, 0.15, n), 0, 1)
    return y, p


def test_youden_threshold_between_classes():
    y, p = data()
    thr = select_threshold(y, p, "youden")
    assert 0.35 < thr < 0.65


def test_sensitivity_threshold_reaches_target():
    y, p = data()
    thr = select_threshold(y, p, "sensitivity", 0.9)
    assert binary_report(y, p, thr)["sensitivity"] >= 0.9
    # c'est le seuil le plus haut : un seuil un peu plus haut passe sous la cible
    assert binary_report(y, p, thr + 1e-3)["sensitivity"] < 0.9 + 1e-3


def test_threshold_needs_both_classes():
    with pytest.raises(ValueError):
        select_threshold(np.ones(10), np.linspace(0, 1, 10))


def test_binary_report_counts():
    r = binary_report(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1]), 0.5)
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (1, 1, 1, 1)
    assert r["sensitivity"] == 0.5 and r["specificity"] == 0.5


def test_bootstrap_ci_contains_point_estimate():
    from sklearn.metrics import roc_auc_score
    y, p = data()
    groups = np.arange(len(y)) // 3
    lo, hi = bootstrap_auc_ci(y, p, groups, n=200)
    assert lo < roc_auc_score(y, p) < hi
