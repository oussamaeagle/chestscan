import numpy as np

from src import config as C

C.setup_tf()
import keras  # noqa: E402
from keras import layers  # noqa: E402

from src.gradcam import box_metrics, gradcam, gradcam_model  # noqa: E402
from src.model import GrayToImageNet, augmentation, weighted_bce  # noqa: E402


def tiny_model(size=32, n_out=3):
    inp = keras.Input((size, size, 1))
    x = layers.Conv2D(8, 3, strides=2, padding="same")(inp)
    x = layers.Activation("relu", name="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(n_out, name="logits")(x)
    return keras.Model(inp, layers.Activation("sigmoid", name="probs")(x))


def test_preprocessing_layer_shape_and_normalisation():
    x = np.full((2, 16, 16, 1), 255.0, np.float32)
    out = np.asarray(GrayToImageNet()(x))
    assert out.shape == (2, 16, 16, 3)
    expected = (1 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    np.testing.assert_allclose(out[0, 0, 0], expected, rtol=1e-5)


def test_gradcam_shape_and_normalisation():
    m = tiny_model()
    gm = gradcam_model(m)
    img = np.random.default_rng(0).uniform(0, 255, (32, 32, 1)).astype(np.float32)
    for k in range(3):
        cam = gradcam(gm, img, k)
        assert cam.shape == (32, 32)
        assert cam.min() >= 0 and cam.max() <= 1 + 1e-6
        assert np.isclose(cam.max(), 1.0) or cam.max() == 0


def test_box_metrics():
    cam = np.zeros((20, 20), np.float32)
    cam[5:8, 5:8] = 1.0
    m = box_metrics(cam, (4, 4, 6, 6))
    assert m["hit"] and np.isclose(m["energy_in_box"], 1.0)
    assert np.isclose(m["box_area"], 36 / 400)
    assert not box_metrics(cam, (12, 12, 5, 5))["hit"]


def test_augmentation_has_no_horizontal_flip():
    aug = augmentation()
    assert not any("flip" in l.__class__.__name__.lower() for l in aug.layers)
    x = np.random.default_rng(0).uniform(0, 255, (2, 32, 32, 1)).astype(np.float32)
    assert np.asarray(aug(x, training=True)).shape == x.shape


def test_weighted_bce_penalises_missed_positives_more():
    loss = weighted_bce([0.9], [0.1])
    miss_pos = float(loss(np.array([[1.0]]), np.array([[0.1]])))
    miss_neg = float(loss(np.array([[0.0]]), np.array([[0.9]])))
    assert miss_pos > miss_neg
