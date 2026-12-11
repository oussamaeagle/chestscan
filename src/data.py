"""Métadonnées, découpage par patient et cache des images redimensionnées."""
from __future__ import annotations

import json
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import config as C


def load_metadata(images_dir: Path = C.IMAGES_DIR, meta_csv: Path = C.META_CSV) -> pd.DataFrame:
    """Métadonnées NIH restreintes aux images effectivement téléchargées."""
    df = pd.read_csv(meta_csv)
    df = df.rename(columns={"Image Index": "image", "Finding Labels": "findings",
                            "Patient ID": "patient", "Patient Age": "age",
                            "Patient Gender": "sex", "View Position": "view"})
    present = {p.name for p in Path(images_dir).glob("*.png")}
    df = df[df["image"].isin(present)].sort_values("image").reset_index(drop=True)
    return df[["image", "findings", "patient", "age", "sex", "view"]]


def label_matrix(findings: pd.Series) -> np.ndarray:
    """Matrice (N, len(LABELS)) : anomalie + constats retenus (0/1)."""
    sets = findings.str.split("|").apply(set)
    cols = [sets.apply(lambda s: int(s != {"No Finding"}))]
    cols += [sets.apply(lambda s, f=f: int(f in s)) for f in C.FINDINGS]
    return np.stack([c.to_numpy() for c in cols], axis=1).astype(np.float32)


def _patient_bucket(pid: int, seed: int = C.SEED) -> float:
    """Valeur pseudo-aléatoire stable dans [0, 1) dérivée de l'identifiant patient."""
    return (zlib.crc32(f"{seed}-{pid}".encode()) % 10_000) / 10_000


def patient_split(df: pd.DataFrame, test_images: set[str] | None = None,
                  val_fraction: float = C.VAL_FRACTION, seed: int = C.SEED) -> pd.Series:
    """Attribue 'train' / 'val' / 'test' au niveau PATIENT.

    - test : patients de la liste officielle NIH test_list.txt (déjà disjointe par patient).
      Si un patient avait des images dans les deux listes, il passe entièrement en test.
    - val : fraction des autres patients, tirée de façon déterministe par hachage de l'ID.
    """
    if test_images is None:
        test_patients = set()
    else:
        test_patients = set(df.loc[df["image"].isin(test_images), "patient"])
    split = pd.Series("train", index=df.index)
    is_test = df["patient"].isin(test_patients)
    is_val = ~is_test & (df["patient"].map(lambda p: _patient_bucket(p, seed)) < val_fraction)
    split[is_val] = "val"
    split[is_test] = "test"
    return split


def load_png(path: Path, size: int = C.IMG_SIZE) -> np.ndarray:
    """Charge une radio NIH en niveaux de gris uint8 (size x size)."""
    with Image.open(path) as im:
        im = im.convert("L")  # quelques images NIH sont en RGBA
        im = im.resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def build_cache(df: pd.DataFrame, images_dir: Path = C.IMAGES_DIR, out: Path = C.CACHE,
                size: int = C.IMG_SIZE, workers: int = 4) -> np.ndarray:
    """Redimensionne une fois toutes les images et les stocke dans un .npy (uint8)."""
    out.mkdir(parents=True, exist_ok=True)
    npy, idx = out / f"images_{size}.npy", out / f"index_{size}.json"
    if npy.exists() and idx.exists() and json.loads(idx.read_text()) == df["image"].tolist():
        return np.load(npy, mmap_mode="r")
    arr = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(len(df), size, size))
    paths = [images_dir / f for f in df["image"]]
    with ThreadPoolExecutor(workers) as ex:
        for i, img in enumerate(ex.map(lambda p: load_png(p, size), paths)):
            arr[i] = img
            if i % 2000 == 0:
                print(f"  cache {i}/{len(df)}", flush=True)
    arr.flush()
    del arr
    idx.write_text(json.dumps(df["image"].tolist()))
    return np.load(npy, mmap_mode="r")


def prepare(size: int = C.IMG_SIZE):
    """Point d'entrée : métadonnées + labels + split + cache."""
    df = load_metadata()
    test_images = set(C.TEST_LIST.read_text().split())
    df["split"] = patient_split(df, test_images)
    y = label_matrix(df["findings"])
    X = build_cache(df, size=size)
    return df, X, y
