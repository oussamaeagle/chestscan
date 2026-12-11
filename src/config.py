"""Paramètres communs du projet ChestScan."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
IMAGES_DIR = RAW / "images"
CACHE = DATA / "cache"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

META_CSV = RAW / "Data_Entry_2017_v2020.csv"
TRAIN_VAL_LIST = RAW / "train_val_list.txt"
TEST_LIST = RAW / "test_list.txt"
BBOX_CSV = RAW / "BBox_List_2017.csv"

# Tâche : multi-label sur les 4 constats les plus fréquents (hors "No Finding")
# + une sortie binaire "anomalie" (au moins un des 14 constats).
FINDINGS = ["Infiltration", "Effusion", "Atelectasis", "Cardiomegaly"]
ABNORMAL = "Anomalie"
LABELS = [ABNORMAL] + FINDINGS
# Les boîtes NIH écrivent "Infiltrate" au lieu de "Infiltration".
BBOX_NAME = {"Infiltrate": "Infiltration"}

IMG_SIZE = 192          # taille du cache et d'entrée du modèle (compromis CPU, voir README)
NIH_SIZE = 1024         # taille des images NIH d'origine
VAL_FRACTION = 0.15     # part des patients train_val gardés pour la validation
SEED = 42


def setup_tf(threads: int = 2):
    """Limite les threads TensorFlow (machine partagée, CPU uniquement)."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(threads)
    except RuntimeError:  # déjà initialisé
        pass
    tf.keras.utils.set_random_seed(SEED)
    return tf
