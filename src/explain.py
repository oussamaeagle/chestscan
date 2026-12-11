"""Figures Grad-CAM (VP / FP / FN) et contrôle de localisation sur les boîtes NIH."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from . import config as C
from .gradcam import box_metrics, gradcam
from .plotting import CMAP, TEXT, apply_style, fr, save_compact

DISPLAY = 512  # résolution d'affichage (la carte est calculée à IMG_SIZE puis agrandie)


def display_image(name: str, X_small: np.ndarray) -> np.ndarray:
    from PIL import Image

    p = C.IMAGES_DIR / name
    if p.exists():
        from .data import load_png
        return load_png(p, DISPLAY)
    return np.asarray(Image.fromarray(np.asarray(X_small)).resize((DISPLAY, DISPLAY)))


def upsample(cam: np.ndarray) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.fromarray(cam).resize((DISPLAY, DISPLAY), Image.BILINEAR))


def overlay(ax, img, cam, alpha=0.6):
    """Superposition douce : l'opacité suit l'intensité de la carte (pas de bords nets)."""
    ax.imshow(img, cmap="gray")
    rgba = plt.get_cmap(CMAP)(cam)
    rgba[..., 3] = alpha * np.clip((cam - 0.1) / 0.9, 0, 1) ** 0.8
    ax.imshow(rgba)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def pick_cases(y, p, thr, n):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    tp = [i for i in pos[np.argsort(-p[pos])] if p[i] >= thr][:n]
    fp = [i for i in neg[np.argsort(-p[neg])] if p[i] >= thr][:n]
    fn = [i for i in pos[np.argsort(p[pos])] if p[i] < thr][:n]
    return {"Vrais positifs": tp, "Faux positifs": fp, "Faux négatifs": fn}


def grid_for_label(lab, k, df, X, preds, gm, thr, path, n=4):
    te = preds["idx_test"]
    cases = pick_cases(preds["y_test"][:, k], preds["cnn_test"][:, k], thr, n)
    fig, axes = plt.subplots(3, n, figsize=(2.7 * n, 3.0 * 3 + 0.6))
    for r, (kind, rows) in enumerate(cases.items()):
        for c in range(n):
            ax = axes[r, c]
            if c >= len(rows):
                ax.axis("off"); continue
            i = te[rows[c]]
            cam = gradcam(gm, np.asarray(X[i], np.float32)[..., None], k)
            overlay(ax, display_image(df["image"][i], X[i]), upsample(cam))
            p = preds["cnn_test"][rows[c], k]
            truth = df["findings"][i].replace("|", ", ").replace("No Finding", "aucun constat")
            truth = truth if len(truth) <= 34 else truth[:33] + "…"
            ax.set_title(f"p = {fr(p, 2)}\nNIH : {truth}", fontsize=7.5, color=TEXT)
            if c == 0:
                ax.set_ylabel(kind, fontsize=10, color=TEXT)
                ax.yaxis.set_visible(True); ax.set_yticks([])
    fig.suptitle(f"Grad-CAM – {lab} (test, seuil de Youden = {fr(thr, 2)})", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_compact(fig, path)
    plt.close(fig)


def bbox_check(df, X, full, gm, preds_split):
    """Pointing game + énergie dans la boîte, pour les images du sous-ensemble ayant une boîte
    NIH d'un des constats modélisés."""
    bb = pd.read_csv(C.BBOX_CSV).iloc[:, :6]
    bb.columns = ["image", "label", "x", "y", "w", "h"]
    bb["label"] = bb["label"].replace(C.BBOX_NAME)
    bb = bb[bb["label"].isin(C.FINDINGS)]
    pos = {n: i for i, n in enumerate(df["image"])}
    bb = bb[bb["image"].isin(pos)].reset_index(drop=True)
    scale = C.IMG_SIZE / C.NIH_SIZE
    rows = []
    for _, r in bb.iterrows():
        i = pos[r["image"]]
        k = C.LABELS.index(r["label"])
        x = np.asarray(X[i], np.float32)[None, ..., None]
        cam = gradcam(gm, x[0], k)
        m = box_metrics(cam, (r.x * scale, r.y * scale, r.w * scale, r.h * scale))
        rows.append({**m, "image": r["image"], "label": r["label"], "split": preds_split[i],
                     "prob": float(full(x, training=False).numpy()[0, k]),
                     "box": [r.x, r.y, r.w, r.h]})
    return pd.DataFrame(rows)


def fig_bbox(res, df, X, gm, path, n=4):
    res = res.sort_values("prob", ascending=False).drop_duplicates("label").head(n)
    fig, axes = plt.subplots(1, len(res), figsize=(3.1 * len(res), 3.6))
    axes = np.atleast_1d(axes)
    pos = {nm: i for i, nm in enumerate(df["image"])}
    for ax, (_, r) in zip(axes, res.iterrows()):
        i = pos[r["image"]]
        cam = gradcam(gm, np.asarray(X[i], np.float32)[..., None], C.LABELS.index(r["label"]))
        overlay(ax, display_image(r["image"], X[i]), upsample(cam))
        s = DISPLAY / C.NIH_SIZE
        x, y, w, h = r["box"]
        ax.add_patch(Rectangle((x * s, y * s), w * s, h * s, fill=False, ec="white", lw=1.6,
                               ls="--"))
        ax.set_title(f"{r['label']} · p = {fr(r['prob'], 2)}\n"
                     f"max dans la boîte : {'oui' if r['hit'] else 'non'}", fontsize=8.5)
    fig.suptitle("Grad-CAM et boîte annotée par un radiologue (NIH, pointillés) – test", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_compact(fig, path)
    plt.close(fig)


def main():
    C.setup_tf()
    from . import data, model as M
    from .evaluate import select_threshold

    apply_style()
    df, X, y = data.prepare()
    _, _, full, _, gm = M.build(len(C.LABELS), C.IMG_SIZE, weights=None)
    full.load_weights(C.MODELS / "chestscan.weights.h5")
    preds = dict(np.load(C.MODELS / "predictions.npz"))

    for lab in C.FINDINGS:
        k = C.LABELS.index(lab)
        thr = select_threshold(preds["y_val"][:, k], preds["cnn_val"][:, k], "youden")
        grid_for_label(lab, k, df, X, preds, gm, thr,
                       C.FIGURES / f"gradcam_{lab.lower()}.png")
        print("grille", lab, flush=True)

    res = bbox_check(df, X, full, gm, df["split"].to_numpy())
    out = {"n_boxes": int(len(res))}
    if len(res):
        fig_bbox(res, df, X, gm, C.FIGURES / "gradcam_bbox.png")
        for name, sub in {"all": res, "test": res[res["split"] == "test"]}.items():
            out[name] = {"n": int(len(sub)),
                         "pointing_game": float(sub["hit"].mean()) if len(sub) else None,
                         "energy_in_box": float(sub["energy_in_box"].mean()) if len(sub) else None,
                         "box_area": float(sub["box_area"].mean()) if len(sub) else None,
                         "per_label": {l: {"n": int(len(g)), "pointing_game": float(g["hit"].mean())}
                                       for l, g in sub.groupby("label")}}
        res.drop(columns=["box"]).to_csv(C.REPORTS / "gradcam_bbox.csv", index=False)
    mpath = C.REPORTS / "metrics.json"
    m = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    m["gradcam"] = out
    mpath.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
