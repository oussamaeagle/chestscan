import numpy as np
import pandas as pd
from PIL import Image

from src import config as C
from src.data import label_matrix, load_png, patient_split


def make_df(n_pat=200, per=3):
    rows = [{"image": f"{p:08d}_{k:03d}.png", "patient": p, "findings": "No Finding"}
            for p in range(1, n_pat + 1) for k in range(per)]
    return pd.DataFrame(rows)


def test_patient_split_has_no_overlap():
    df = make_df()
    test_imgs = {f"{p:08d}_000.png" for p in range(1, 41)}  # 1re image seulement
    s = patient_split(df, test_imgs)
    pats = {k: set(df.loc[s == k, "patient"]) for k in ("train", "val", "test")}
    assert not pats["train"] & pats["val"]
    assert not pats["train"] & pats["test"]
    assert not pats["val"] & pats["test"]
    # toutes les images d'un patient test vont en test, même celles hors liste
    assert pats["test"] == set(range(1, 41))
    assert (s == "test").sum() == 40 * 3
    assert 0.05 < (s == "val").mean() < 0.3


def test_patient_split_is_deterministic():
    df = make_df()
    assert patient_split(df, set()).equals(patient_split(df, set()))


def test_label_matrix():
    y = label_matrix(pd.Series(["No Finding", "Effusion|Mass", "Hernia", "Cardiomegaly|Infiltration"]))
    assert y.shape == (4, len(C.LABELS))
    assert y[:, 0].tolist() == [0, 1, 1, 1]  # anomalie = au moins un constat
    assert y[1, C.LABELS.index("Effusion")] == 1
    assert y[2, 1:].sum() == 0  # Hernia n'est pas une sortie
    assert y[3, C.LABELS.index("Cardiomegaly")] == 1 and y[3, C.LABELS.index("Infiltration")] == 1


def test_load_png_shape_and_range(tmp_path):
    rgba = np.random.default_rng(0).integers(0, 256, (300, 300, 4), dtype=np.uint8)
    p = tmp_path / "x.png"
    Image.fromarray(rgba, "RGBA").save(p)
    img = load_png(p, 64)
    assert img.shape == (64, 64) and img.dtype == np.uint8
    assert img.min() >= 0 and img.max() <= 255
