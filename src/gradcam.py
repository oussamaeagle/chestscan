"""Grad-CAM (Selvaraju et al., 2017) avec tf.GradientTape sur la dernière couche convolutive."""
from __future__ import annotations

import numpy as np
import tensorflow as tf
import keras


def gradcam_model(model: keras.Model, conv_layer: str = "relu", logits_layer: str = "logits"):
    """Modèle auxiliaire : image -> (activations de `conv_layer`, logits)."""
    return keras.Model(model.inputs,
                       [model.get_layer(conv_layer).output, model.get_layer(logits_layer).output])


def gradcam(grad_model: keras.Model, image: np.ndarray, class_idx: int) -> np.ndarray:
    """Carte Grad-CAM normalisée dans [0, 1], à la taille de l'image d'entrée.

    image : (H, W, C) ou (1, H, W, C). On dérive le LOGIT (avant sigmoïde) pour éviter
    la saturation des gradients quand la probabilité est proche de 0 ou 1.
    """
    x = tf.convert_to_tensor(image if image.ndim == 4 else image[None], tf.float32)
    with tf.GradientTape() as tape:
        conv, logits = grad_model(x, training=False)
        score = logits[:, class_idx]
    grads = tape.gradient(score, conv)                      # (1, h, w, k)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)  # importance de chaque canal
    cam = tf.nn.relu(tf.reduce_sum(weights * conv, axis=-1))[0]  # (h, w)
    cam = tf.image.resize(cam[..., None], x.shape[1:3], method="bilinear")[..., 0].numpy()
    m = cam.max()
    return (cam / m).astype(np.float32) if m > 0 else np.zeros_like(cam, dtype=np.float32)


def box_metrics(cam: np.ndarray, box: tuple[float, float, float, float]) -> dict:
    """Contrôle de localisation sur une boîte (x, y, w, h) en pixels de la carte.

    - hit : le maximum de la carte tombe dans la boîte (« pointing game »).
    - energy_in_box : part de l'énergie Grad-CAM dans la boîte.
    - box_area : part de l'image couverte par la boîte (= énergie attendue au hasard).
    """
    H, W = cam.shape
    x, y, w, h = box
    x0, y0 = max(int(np.floor(x)), 0), max(int(np.floor(y)), 0)
    x1, y1 = min(int(np.ceil(x + w)), W), min(int(np.ceil(y + h)), H)
    mask = np.zeros_like(cam, dtype=bool)
    mask[y0:y1, x0:x1] = True
    r, c = np.unravel_index(np.argmax(cam), cam.shape)
    total = cam.sum()
    return {
        "hit": bool(mask[r, c]),
        "energy_in_box": float(cam[mask].sum() / total) if total > 0 else 0.0,
        "box_area": float(mask.mean()),
    }
