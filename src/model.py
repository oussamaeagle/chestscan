"""DenseNet121 (style CheXNet) découpé pour un entraînement CPU réaliste.

Le réseau est coupé en deux :
- `stem` : de l'entrée jusqu'à `conv5_block{SPLIT-1}_concat` (gelé, ~97 % du calcul).
  Ses activations sont calculées UNE fois et mises en cache.
- `tail` : les derniers blocs denses (conv5_block{SPLIT}..16), la BN finale, puis la tête
  (pooling global + dropout + dense). C'est la partie entraînée/fine-tunée.

Le modèle complet (`full`) réutilise exactement les mêmes couches : il sert à l'inférence
sur image brute et à Grad-CAM.
"""
from __future__ import annotations

import keras
from keras import layers, ops

SPLIT_BLOCK = 13          # premier bloc dense de conv5 réentraîné (13..16)
LAST_CONV = "relu"        # dernière activation convolutive de DenseNet121 (Grad-CAM)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@keras.saving.register_keras_serializable(package="chestscan")
class GrayToImageNet(layers.Layer):
    """(H, W, 1) en [0, 255] -> (H, W, 3) normalisé comme les poids ImageNet de DenseNet."""

    def call(self, x):
        x = ops.cast(x, "float32") / 255.0
        x = ops.concatenate([x, x, x], axis=-1)
        mean = ops.convert_to_tensor(IMAGENET_MEAN, dtype="float32")
        std = ops.convert_to_tensor(IMAGENET_STD, dtype="float32")
        return (x - mean) / std


def augmentation(seed: int = 42) -> keras.Sequential:
    """Augmentation légère SANS retournement horizontal.

    Un flip gauche/droite placerait le cœur à droite (dextrocardie artificielle) et
    inverserait les marqueurs de latéralité « L/R » : l'image ne serait plus une radio
    plausible et la Cardiomégalie deviendrait plus difficile à apprendre.
    """
    return keras.Sequential([
        layers.RandomRotation(0.02, fill_mode="constant", seed=seed),   # ±7°
        layers.RandomZoom(0.08, fill_mode="constant", seed=seed),
        layers.RandomContrast(0.15, seed=seed),
    ], name="augmentation")


def _apply_tail(x, base, start: int = SPLIT_BLOCK):
    """Ré-applique les couches de DenseNet121 à partir de conv5_block{start}."""
    for b in range(start, 17):
        p = f"conv5_block{b}_"
        y = base.get_layer(p + "0_bn")(x)
        y = base.get_layer(p + "0_relu")(y)
        y = base.get_layer(p + "1_conv")(y)
        y = base.get_layer(p + "1_bn")(y)
        y = base.get_layer(p + "1_relu")(y)
        y = base.get_layer(p + "2_conv")(y)
        x = base.get_layer(p + "concat")([x, y])
    x = base.get_layer("bn")(x)
    return base.get_layer(LAST_CONV)(x)


def build(n_out: int, size: int, weights: str | None = "imagenet", dropout: float = 0.3,
          split_block: int = SPLIT_BLOCK):
    """Retourne (stem, tail, full, base, cam).

    stem : image (size, size, 1) -> activations conv5_block{split-1}_concat
    tail : ces activations -> probabilités (n_out sigmoïdes)
    full : image -> probabilités (mêmes poids partagés)
    cam  : image -> (activations de la dernière couche conv, logits), pour Grad-CAM.
           Les couches étant partagées entre `tail` et `full`, `layer.output` désignerait
           le premier appel : on construit donc explicitement ce modèle sur le graphe de `full`.
    """
    base = keras.applications.DenseNet121(include_top=False, weights=weights,
                                          input_shape=(size, size, 3))
    cut = base.get_layer(f"conv5_block{split_block - 1}_concat").output
    backbone_to_cut = keras.Model(base.input, cut, name="densenet_stem")
    backbone_to_cut.trainable = False

    gap = layers.GlobalAveragePooling2D(name="gap")
    drop = layers.Dropout(dropout, name="dropout")
    logits = layers.Dense(n_out, name="logits")
    probs = layers.Activation("sigmoid", name="probs")

    # stem : image -> activations mises en cache
    img = keras.Input((size, size, 1), name="image")
    prep = GrayToImageNet(name="to_imagenet")
    stem = keras.Model(img, backbone_to_cut(prep(img)), name="stem")

    # tail : activations -> probabilités
    t_in = keras.Input(cut.shape[1:], name="cached")
    t_feat = _apply_tail(t_in, base, split_block)
    tail = keras.Model(t_in, probs(logits(drop(gap(t_feat)))), name="tail")

    # full : image -> probabilités (pour Grad-CAM / démo)
    f_feat = _apply_tail(backbone_to_cut(prep(img)), base, split_block)
    f_logits = logits(drop(gap(f_feat)))
    full = keras.Model(img, probs(f_logits), name="chestscan")
    cam = keras.Model(img, [f_feat, f_logits], name="chestscan_cam")
    return stem, tail, full, base, cam


def set_tail_trainable(base, tail, train_backbone: bool, split_block: int = SPLIT_BLOCK):
    """Phase 1 : tête seule. Phase 2 : + convolutions des derniers blocs (BN gelées)."""
    names = {f"conv5_block{b}_{k}_conv" for b in range(split_block, 17) for k in (1, 2)}
    for layer in tail.layers:
        if layer.name in ("logits",):
            layer.trainable = True
        elif layer.name in names:
            layer.trainable = train_backbone
        elif layer.weights:
            layer.trainable = False  # BatchNorm en mode inférence (petit jeu de données)


def weighted_bce(pos_weight, neg_weight):
    """Entropie croisée binaire pondérée par classe (déséquilibre, à la CheXNet)."""
    pw = ops.convert_to_tensor(pos_weight, "float32")
    nw = ops.convert_to_tensor(neg_weight, "float32")

    def loss(y_true, y_pred):
        y_true = ops.cast(y_true, "float32")
        y_pred = ops.clip(ops.cast(y_pred, "float32"), 1e-7, 1 - 1e-7)
        l = -(pw * y_true * ops.log(y_pred) + nw * (1 - y_true) * ops.log(1 - y_pred))
        return ops.mean(l)

    return loss
