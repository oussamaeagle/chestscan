"""Entraînement : baselines + DenseNet121 (tête puis fine-tuning des derniers blocs).

Sorties : models/chestscan.weights.h5, models/predictions.npz, reports/history.json
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import config as C


def batches(A, y, idx, batch, shuffle, seed=0):
    """Générateur de lots depuis le cache mémoire-mappé (float16 -> float32)."""
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(idx) if shuffle else idx
        for i in range(0, len(order), batch):
            j = np.sort(order[i:i + batch])
            yield A[j].astype(np.float32), y[j]
        if not shuffle:
            return


def make_ds(A, y, idx, batch, shuffle, seed=0):
    import tensorflow as tf

    sig = (tf.TensorSpec((None,) + A.shape[1:], tf.float32),
           tf.TensorSpec((None, y.shape[1]), tf.float32))
    ds = tf.data.Dataset.from_generator(lambda: batches(A, y, idx, batch, shuffle, seed),
                                        output_signature=sig)
    return ds.prefetch(2)


def predict_tail(tail, A, idx, batch=128):
    out = []
    for i in range(0, len(idx), batch):
        out.append(tail(A[idx[i:i + batch]].astype(np.float32), training=False).numpy())
    return np.concatenate(out)


def class_weights(y_train: np.ndarray):
    """Poids à la CheXNet : w+ = N-/N, w- = N+/N (normalisés pour sommer à 1 par classe)."""
    pos = y_train.mean(axis=0)
    return (1 - pos).astype(np.float32), pos.astype(np.float32)


def downsample(X: np.ndarray, size: int = 32) -> np.ndarray:
    from PIL import Image

    return np.stack([np.asarray(Image.fromarray(np.asarray(x)).resize((size, size), Image.BILINEAR))
                     for x in X]).reshape(len(X), -1).astype(np.float32) / 255.0


def logreg_baseline(F_tr, y_tr, F_ev_list):
    """Une régression logistique pondérée (class_weight='balanced') par sortie."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    outs = [np.zeros((len(F), y_tr.shape[1]), np.float32) for F in F_ev_list]
    for k in range(y_tr.shape[1]):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000,
                                                                 class_weight="balanced"))
        clf.fit(F_tr, y_tr[:, k])
        for o, F in zip(outs, F_ev_list):
            o[:, k] = clf.predict_proba(F)[:, 1]
    return outs


def main(head_epochs: int = 12, ft_epochs: int = 10, batch: int = 64):
    tf = C.setup_tf()
    import keras
    from . import data, model as M
    from .features import extract_stem

    t0 = time.time()
    df, X, y = data.prepare()
    stem, tail, full, base, _ = M.build(len(C.LABELS), C.IMG_SIZE)
    A = extract_stem(X, stem, C.CACHE / f"stem_{C.IMG_SIZE}_b{M.SPLIT_BLOCK}.npy")
    A = np.asarray(A)  # ~1 Go en float16 : tient en mémoire

    split = df["split"].to_numpy()
    tr, va, te = (np.where(split == s)[0] for s in ("train", "val", "test"))
    print({s: len(i) for s, i in zip(("train", "val", "test"), (tr, va, te))})
    preds = {"y_val": y[va], "y_test": y[te], "idx_val": va, "idx_test": te}

    # --- Baseline 1 : régression logistique sur pixels 32x32 ------------------------
    print("Baseline pixels...", flush=True)
    P = downsample(X)
    preds["pixels_val"], preds["pixels_test"] = logreg_baseline(P[tr], y[tr], [P[va], P[te]])

    # --- Baseline 2 : régression logistique sur descripteurs ImageNet gelés ------------
    print("Baseline descripteurs ImageNet gelés...", flush=True)
    feat = keras.Model(tail.input, tail.get_layer("gap").output)
    G = predict_tail(feat, A, np.arange(len(A)))
    preds["frozen_val"], preds["frozen_test"] = logreg_baseline(G[tr], y[tr], [G[va], G[te]])

    # --- DenseNet121 : phase 1 (tête) puis phase 2 (blocs conv5_13..16) -------------
    pw, nw = class_weights(y[tr])
    hist = {}
    for phase, (train_bb, lr, epochs) in {"tete": (False, 1e-3, head_epochs),
                                          "fine_tuning": (True, 1e-4, ft_epochs)}.items():
        M.set_tail_trainable(base, tail, train_bb)
        tail.compile(optimizer=keras.optimizers.Adam(lr, weight_decay=1e-4 if train_bb else None),
                     loss=M.weighted_bce(pw, nw),
                     metrics=[keras.metrics.AUC(multi_label=True, num_labels=len(C.LABELS),
                                                name="auc")])
        cb = [keras.callbacks.EarlyStopping("val_auc", mode="max", patience=3,
                                            restore_best_weights=True),
              keras.callbacks.ReduceLROnPlateau("val_auc", mode="max", factor=0.3, patience=1)]
        h = tail.fit(make_ds(A, y, tr, batch, True, seed=len(hist)),
                     steps_per_epoch=int(np.ceil(len(tr) / batch)),
                     validation_data=make_ds(A, y, va, 256, False),
                     epochs=epochs, callbacks=cb, verbose=2)
        hist[phase] = {k: [float(v) for v in vals] for k, vals in h.history.items()}
        print(f"phase {phase} : {time.time() - t0:.0f} s", flush=True)

    preds["cnn_val"] = predict_tail(tail, A, va)
    preds["cnn_test"] = predict_tail(tail, A, te)

    C.MODELS.mkdir(exist_ok=True)
    full.save_weights(C.MODELS / "chestscan.weights.h5")
    np.savez_compressed(C.MODELS / "predictions.npz", **preds)
    C.REPORTS.mkdir(exist_ok=True)
    (C.REPORTS / "history.json").write_text(json.dumps(
        {"phases": hist, "train_seconds": round(time.time() - t0)}, indent=1))
    print(f"Terminé en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
