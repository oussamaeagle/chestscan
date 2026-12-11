"""Calcul (une seule fois, reprenable) des activations du tronc DenseNet121 gelé."""
from __future__ import annotations

import time

import numpy as np

from . import config as C


def extract_stem(X: np.ndarray, stem, out_path, batch: int = 32) -> np.ndarray:
    """Activations (N, h, w, c) en float16 dans un .npy mémoire-mappé, avec reprise."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_path = out_path.with_suffix(".progress")
    shape = (len(X),) + tuple(stem.output.shape[1:])
    if out_path.exists() and done_path.exists():
        start = int(done_path.read_text())
        A = np.load(out_path, mmap_mode="r+")
        if A.shape != shape:
            start, A = 0, np.lib.format.open_memmap(out_path, "w+", np.float16, shape)
    else:
        start, A = 0, np.lib.format.open_memmap(out_path, "w+", np.float16, shape)
    if start >= len(X):
        return np.load(out_path, mmap_mode="r")
    import tensorflow as tf

    f = tf.function(lambda a: stem(a, training=False), reduce_retracing=True)
    t0 = time.time()
    for i in range(start, len(X), batch):
        xb = np.asarray(X[i:i + batch], dtype=np.float32)[..., None]
        A[i:i + len(xb)] = f(xb).numpy().astype(np.float16)
        if (i // batch) % 20 == 0:
            A.flush()
            done_path.write_text(str(i + len(xb)))
            rate = (i + len(xb) - start) / (time.time() - t0)
            print(f"  tronc {i + len(xb)}/{len(X)} ({rate:.1f} img/s)", flush=True)
    A.flush()
    done_path.write_text(str(len(X)))
    del A
    return np.load(out_path, mmap_mode="r")


def main():
    C.setup_tf()
    from . import data, model as M

    df, X, y = data.prepare()
    stem, *_ = M.build(len(C.LABELS), C.IMG_SIZE)
    extract_stem(X, stem, C.CACHE / f"stem_{C.IMG_SIZE}_b{M.SPLIT_BLOCK}.npy")


if __name__ == "__main__":
    main()
