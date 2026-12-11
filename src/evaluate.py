"""Évaluation sur le test (patients disjoints) : métriques, tableaux et figures."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

from . import config as C
from .metrics import auc_scores, binary_report, bootstrap_auc_ci, select_threshold
from .plotting import COLORS, GRID, MUTED, RED, TEXT, apply_style, fr

MODELS = {"cnn": "DenseNet121 fine-tuné", "frozen": "Rég. logistique sur descripteurs ImageNet gelés",
          "pixels": "Rég. logistique sur pixels 32×32"}


def dataset_summary(df, y):
    out = {}
    for s in ("train", "val", "test"):
        m = (df["split"] == s).to_numpy()
        out[s] = {"images": int(m.sum()), "patients": int(df.loc[m, "patient"].nunique()),
                  "prevalence": {lab: float(y[m, k].mean()) for k, lab in enumerate(C.LABELS)},
                  "positives": {lab: int(y[m, k].sum()) for k, lab in enumerate(C.LABELS)},
                  "ap_fraction": float((df.loc[m, "view"] == "AP").mean()),
                  "images_per_patient": float(m.sum() / df.loc[m, "patient"].nunique())}
    out["total"] = {"images": len(df), "patients": int(df["patient"].nunique())}
    # contrôle anti-fuite
    pats = {s: set(df.loc[df["split"] == s, "patient"]) for s in ("train", "val", "test")}
    out["patient_overlap"] = {"train_val": len(pats["train"] & pats["val"]),
                              "train_test": len(pats["train"] & pats["test"]),
                              "val_test": len(pats["val"] & pats["test"])}
    return out


def compute(preds, df):
    yv, yt = preds["y_val"], preds["y_test"]
    groups = df["patient"].to_numpy()[preds["idx_test"]]
    res = {}
    for key in MODELS:
        pv, pt = preds[f"{key}_val"], preds[f"{key}_test"]
        per = {}
        for k, lab in enumerate(C.LABELS):
            auc, ap = auc_scores(yt[:, k], pt[:, k])
            d = {"roc_auc": auc, "pr_auc": ap, "prevalence_test": float(yt[:, k].mean())}
            if key == "cnn":
                d["roc_auc_ci95"] = bootstrap_auc_ci(yt[:, k], pt[:, k], groups)
                d["val_roc_auc"] = auc_scores(yv[:, k], pv[:, k])[0]
                views = df["view"].to_numpy()[preds["idx_test"]]
                for v in ("PA", "AP"):
                    mv = views == v
                    d[f"test_roc_auc_{v}"] = auc_scores(yt[mv, k], pt[mv, k])[0]
                for meth in ("youden", "sensitivity"):
                    thr = select_threshold(yv[:, k], pv[:, k], meth, 0.90)
                    d[f"op_{meth}"] = binary_report(yt[:, k], pt[:, k], thr)
            per[lab] = d
        res[key] = {"per_label": per,
                    "macro_val_auc_findings": float(np.mean([per[f]["val_roc_auc"] for f in C.FINDINGS]))
                    if key == "cnn" else None,
                    "macro_auc_findings": float(np.mean([per[f]["roc_auc"] for f in C.FINDINGS])),
                    "macro_pr_auc_findings": float(np.mean([per[f]["pr_auc"] for f in C.FINDINGS]))}
    return res


# ----------------------------------------------------------------------------- figures
def fig_roc(preds, res, path):
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9), sharey=True)
    for k, (lab, ax) in enumerate(zip(C.LABELS, axes)):
        for key, color in zip(MODELS, COLORS):
            fpr, tpr, _ = roc_curve(preds["y_test"][:, k], preds[f"{key}_test"][:, k])
            auc = res[key]["per_label"][lab]["roc_auc"]
            ax.plot(fpr, tpr, color=color, lw=2 if key == "cnn" else 1.4,
                    label=f"{['DenseNet121', 'Descr. gelés + LR', 'Pixels + LR'][list(MODELS).index(key)]} ({fr(auc)})")
        ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=0.8)
        ax.set_title(lab, color=TEXT)
        ax.set_xlabel("1 − spécificité")
        ax.set_aspect("equal")
        ax.legend(loc="lower right", fontsize=7.5, title="AUC test", title_fontsize=7.5)
    axes[0].set_ylabel("Sensibilité")
    fig.suptitle("Courbes ROC sur le test (patients disjoints)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_history(hist, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    off = 0
    for phase, color in zip(("tete", "fine_tuning"), COLORS):
        h = hist["phases"][phase]
        ep = np.arange(1, len(h["loss"]) + 1) + off
        name = "tête seule" if phase == "tete" else "fine-tuning conv5"
        axes[0].plot(ep, h["loss"], color=color, label=f"train – {name}")
        axes[0].plot(ep, h["val_loss"], color=color, ls="--", label=f"validation – {name}")
        axes[1].plot(ep, h["auc"], color=color, label=f"train – {name}")
        axes[1].plot(ep, h["val_auc"], color=color, ls="--", label=f"validation – {name}")
        off += len(h["loss"])
    axes[0].set_title("Perte (BCE pondérée)"); axes[1].set_title("AUC moyenne (5 sorties)")
    from matplotlib.ticker import MaxNLocator
    n_head = len(hist["phases"]["tete"]["loss"])
    for ax in axes:
        ax.set_xlabel("Époque")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.axvline(n_head + 0.5, color=MUTED, lw=0.8, ls=":")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_confusion(res, path):
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.3))
    for lab, ax in zip(C.LABELS, axes):
        op = res["cnn"]["per_label"][lab]["op_youden"]
        m = np.array([[op["tn"], op["fp"]], [op["fn"], op["tp"]]])
        ax.imshow(m / m.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                frac = m[i, j] / m[i].sum()
                ax.text(j, i, f"{m[i, j]}\n({fr(100 * frac, 0)} %)", ha="center", va="center",
                        color="white" if frac > 0.6 else TEXT, fontsize=9)
        ax.set_xticks([0, 1], ["prédit −", "prédit +"]); ax.set_yticks([0, 1], ["réel −", "réel +"])
        ax.grid(False)
        ax.set_title(f"{lab}\nsens. {fr(op['sensitivity'], 2)} · spéc. {fr(op['specificity'], 2)}",
                     fontsize=9.5)
    fig.suptitle("Matrices de confusion sur le test (seuil de Youden choisi sur la validation)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_calibration(preds, path):
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=0.8, label="calibration parfaite")
    for k, (lab, color) in enumerate(zip(C.LABELS, COLORS)):
        fp, mp = calibration_curve(preds["y_test"][:, k], preds["cnn_test"][:, k], n_bins=8,
                                   strategy="quantile")
        ax.plot(mp, fp, marker="o", ms=3, color=color, label=lab)
    ax.set_xlabel("Probabilité prédite"); ax.set_ylabel("Fréquence observée")
    ax.set_title("Calibration (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- rapport
def write_markdown(summary, res, path):
    L = ["# Métriques ChestScan", "",
         f"Sous-ensemble NIH ChestX-ray14 : **{summary['total']['images']} images, "
         f"{summary['total']['patients']} patients**. Découpage par patient "
         f"(chevauchements : {summary['patient_overlap']}).", "",
         "## Effectifs et prévalences", "",
         "| Split | Images | Patients | " + " | ".join(C.LABELS) + " |",
         "|---|---:|---:|" + "---:|" * len(C.LABELS)]
    for s in ("train", "val", "test"):
        d = summary[s]
        L.append(f"| {s} | {d['images']} | {d['patients']} | " + " | ".join(
            f"{fr(100 * d['prevalence'][l], 1)} % ({d['positives'][l]})" for l in C.LABELS) + " |")
    L += ["", "Images en incidence AP (au lit, patients hospitalisés) : " + ", ".join(
        f"{s} {fr(100 * summary[s]['ap_fraction'], 0)} %" for s in ("train", "val", "test"))
        + " ; images par patient : " + ", ".join(
        f"{s} {fr(summary[s]['images_per_patient'], 1)}" for s in ("train", "val", "test")) + ".",
        "", "## ROC-AUC sur le test", "",
          "| Sortie | DenseNet121 | IC 95 % (bootstrap patients) | PR-AUC | Descr. gelés + LR | Pixels + LR |",
          "|---|---:|---:|---:|---:|---:|"]
    for lab in C.LABELS:
        c = res["cnn"]["per_label"][lab]
        lo, hi = c["roc_auc_ci95"]
        L.append(f"| {lab} | **{fr(c['roc_auc'])}** | {fr(lo)} – {fr(hi)} | {fr(c['pr_auc'])} | "
                 f"{fr(res['frozen']['per_label'][lab]['roc_auc'])} | "
                 f"{fr(res['pixels']['per_label'][lab]['roc_auc'])} |")
    L.append(f"| **Macro (4 constats)** | **{fr(res['cnn']['macro_auc_findings'])}** | | "
             f"{fr(res['cnn']['macro_pr_auc_findings'])} | {fr(res['frozen']['macro_auc_findings'])} | "
             f"{fr(res['pixels']['macro_auc_findings'])} |")
    L += ["", "## Validation vs test, et test par incidence (DenseNet121)", "",
          "| Sortie | AUC validation | AUC test | AUC test PA | AUC test AP |",
          "|---|---:|---:|---:|---:|"]
    for lab in C.LABELS:
        c = res["cnn"]["per_label"][lab]
        L.append(f"| {lab} | {fr(c['val_roc_auc'])} | {fr(c['roc_auc'])} | "
                 f"{fr(c['test_roc_auc_PA'])} | {fr(c['test_roc_auc_AP'])} |")
    L.append(f"| **Macro (4 constats)** | {fr(res['cnn']['macro_val_auc_findings'])} | "
             f"{fr(res['cnn']['macro_auc_findings'])} | | |")
    for meth, title in (("youden", "Seuil de Youden (choisi sur la validation)"),
                        ("sensitivity", "Seuil « sensibilité ≥ 0,90 » (choisi sur la validation)")):
        L += ["", f"## {title}", "",
              "| Sortie | Seuil | Sensibilité | Spécificité | VPP | VPN | VP | FP | VN | FN |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for lab in C.LABELS:
            o = res["cnn"]["per_label"][lab][f"op_{meth}"]
            L.append(f"| {lab} | {fr(o['threshold'])} | {fr(o['sensitivity'], 2)} | "
                     f"{fr(o['specificity'], 2)} | {fr(o['ppv'], 2)} | {fr(o['npv'], 2)} | "
                     f"{o['tp']} | {o['fp']} | {o['tn']} | {o['fn']} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    from . import data

    apply_style()
    df = data.load_metadata()
    df["split"] = data.patient_split(df, set(C.TEST_LIST.read_text().split()))
    y = data.label_matrix(df["findings"])
    preds = dict(np.load(C.MODELS / "predictions.npz"))
    summary = dataset_summary(df, y)
    res = compute(preds, df)
    hist = json.loads((C.REPORTS / "history.json").read_text())
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig_roc(preds, res, C.FIGURES / "roc_curves.png")
    fig_history(hist, C.FIGURES / "training_curves.png")
    fig_confusion(res, C.FIGURES / "confusion_matrices.png")
    fig_calibration(preds, C.FIGURES / "calibration.png")
    out = {"dataset": summary, "results": res, "train_seconds": hist.get("train_seconds"),
           "img_size": C.IMG_SIZE, "labels": C.LABELS}
    old = C.REPORTS / "metrics.json"
    if old.exists():  # conserve la section Grad-CAM si déjà calculée
        prev = json.loads(old.read_text())
        if "gradcam" in prev:
            out["gradcam"] = prev["gradcam"]
    old.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    write_markdown(summary, res, C.REPORTS / "metrics.md")
    print(json.dumps({k: round(v["macro_auc_findings"], 3) for k, v in res.items()}))


if __name__ == "__main__":
    main()
