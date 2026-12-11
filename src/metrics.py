"""Métriques : AUC, seuils choisis sur la validation, sensibilité/spécificité, bootstrap patient."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def select_threshold(y: np.ndarray, p: np.ndarray, method: str = "youden",
                     target_sensitivity: float = 0.90) -> float:
    """Seuil choisi sur la VALIDATION.

    - 'youden' : maximise sensibilité + spécificité - 1.
    - 'sensitivity' : seuil le plus haut garantissant sensibilité >= target.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if y.min() == y.max():
        raise ValueError("Il faut des positifs et des négatifs pour choisir un seuil.")
    fpr, tpr, thr = roc_curve(y, p)
    thr = np.minimum(thr, 1.0)  # sklearn met +inf au premier seuil
    if method == "youden":
        return float(thr[np.argmax(tpr - fpr)])
    if method == "sensitivity":
        ok = np.where(tpr >= target_sensitivity)[0]
        return float(thr[ok[0]])  # premier point atteignant la cible = seuil le plus haut
    raise ValueError(method)


def binary_report(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return {
        "threshold": float(thr),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "ppv": tp / max(tp + fp, 1),
        "npv": tn / max(tn + fn, 1),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def auc_scores(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def bootstrap_auc_ci(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n: int = 500,
                     seed: int = 0) -> tuple[float, float]:
    """IC 95 % de l'AUC par bootstrap au niveau PATIENT (images d'un patient corrélées)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
