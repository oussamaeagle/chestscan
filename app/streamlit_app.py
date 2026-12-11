"""Démo ChestScan : prédiction + Grad-CAM sur une radiographie téléversée.

Lancer : streamlit run app/streamlit_app.py   (après `python run_all.py`)
"""
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

st.set_page_config(page_title="ChestScan", layout="wide")
st.title("ChestScan – radiographie thoracique + Grad-CAM")
st.error("**Démonstrateur pédagogique — ce n'est PAS un dispositif médical.** "
         "Les sorties ne doivent jamais servir à un diagnostic ou à une décision clinique.")


@st.cache_resource
def load():
    C.setup_tf()
    from src import model as M

    _, _, full, _, cam = M.build(len(C.LABELS), C.IMG_SIZE, weights=None)
    full.load_weights(C.MODELS / "chestscan.weights.h5")
    return full, cam


weights = C.MODELS / "chestscan.weights.h5"
if not weights.exists():
    st.warning("Poids absents : lancez d'abord `python run_all.py`.")
    st.stop()

file = st.file_uploader("Radiographie de face (PNG/JPG)", type=["png", "jpg", "jpeg"])
if file:
    from src.gradcam import gradcam
    import matplotlib.cm as cm

    full, gm = load()
    img = Image.open(file).convert("L")
    x = np.asarray(img.resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR), np.float32)[..., None]
    probs = full(x[None], training=False).numpy()[0]
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Probabilités (non calibrées)")
        for lab, p in zip(C.LABELS, probs):
            st.progress(float(p), text=f"{lab} : {p:.2f}".replace(".", ","))
        target = st.selectbox("Sortie expliquée par Grad-CAM", C.LABELS,
                              index=int(np.argmax(probs[1:]) + 1))
    with c2:
        cam = gradcam(gm, x, C.LABELS.index(target))
        disp = np.asarray(img.resize((512, 512)), np.float32) / 255
        heat = cm.turbo(np.asarray(Image.fromarray(cam).resize((512, 512))))[..., :3]
        mix = 0.6 * np.repeat(disp[..., None], 3, -1) + 0.4 * heat
        st.image(np.clip(mix, 0, 1), caption=f"Grad-CAM – {target}", use_container_width=True)
    st.caption("Modèle entraîné sur un sous-ensemble de NIH ChestX-ray14 (Wang et al., CVPR 2017). "
               "Grad-CAM montre les zones qui ont influencé le score, pas une localisation de lésion.")
