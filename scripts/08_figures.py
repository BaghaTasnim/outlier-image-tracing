"""
08_figures.py : trois figures statiques pour le rapport et les diapositives (Asma).

Entrées : data/features.csv, data/ground_truth.csv, data/originals/, data/images/
Sorties : data/figures/s1_avant_apres.png        S1 avant / après, même échelle (chapitre 4)
          data/figures/flou_ecdf_par_camera.png  répartition cumulée du flou par caméra (chapitre 2)
          data/figures/correlation_spearman.png  corrélations entre les trois mesures (chapitre 2)

Règles du cours appliquées : gris pour le contexte, une seule couleur d'accent (orange), titre qui énonce
le message calculé sur les données, mêmes échelles avant/après, étiquettes directes plutôt que légende.

La vérité terrain n'est lue que pour la figure S1 (choisir des images réellement assombries) :
cette figure illustre la fabrication des données, elle n'est pas un résultat de l'outil.

Utilisation (depuis la racine du projet) :  python scripts/08_figures.py
Dépendances : numpy, pandas, pillow, matplotlib.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

SEED = 42
DATA = Path("data")
OUT = DATA / "figures"
GREY, ACCENT, INK = "#B8BDC9", "#F15E22", "#2B2D33"
N_EXAMPLES = 4

plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9AA0AE", "axes.titleweight": "bold", "savefig.dpi": 200, "savefig.bbox": "tight",
})


MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
          "novembre", "décembre"]


def french_date(iso: str) -> str:
    """'2026-10-18' -> '18 octobre'."""
    year, month, day = iso.split("-")
    return f"{int(day)} {MONTHS[int(month) - 1]}"


def gray(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float64)


def rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


# ----------------------------------------------------------------------
# Figure 1 : S1 avant / après (même échelle, même position)
# ----------------------------------------------------------------------
def figure_s1(feat: pd.DataFrame, truth: pd.DataFrame) -> Path:
    ids = sorted(truth.loc[truth["scenario_id"] == "S1", "image_id"])
    rng = np.random.default_rng(SEED)
    chosen = [ids[i] for i in sorted(rng.choice(len(ids), size=min(N_EXAMPLES, len(ids)), replace=False))]
    day = feat.loc[feat["image_id"].isin(ids), "upload_date"].mode()[0]
    all_before = np.mean([gray(DATA / "originals" / f"{i}.jpg").mean() for i in ids])
    all_after = np.mean([gray(DATA / "images" / f"{i}.jpg").mean() for i in ids])

    fig, axes = plt.subplots(3, len(chosen), figsize=(3.1 * len(chosen), 8.2),
                             gridspec_kw={"height_ratios": [1, 1, 0.8]})
    bins = np.arange(0, 257, 8)
    hists = []
    for col, image_id in enumerate(chosen):
        before, after = gray(DATA / "originals" / f"{image_id}.jpg"), gray(DATA / "images" / f"{image_id}.jpg")
        hists.append((np.histogram(before, bins)[0] / before.size, np.histogram(after, bins)[0] / after.size,
                      before.mean(), after.mean()))
    ymax = max(max(h[0].max(), h[1].max()) for h in hists) * 1.1

    for col, image_id in enumerate(chosen):
        b_hist, a_hist, b_mean, a_mean = hists[col]
        axes[0, col].imshow(rgb(DATA / "originals" / f"{image_id}.jpg"))
        axes[1, col].imshow(rgb(DATA / "images" / f"{image_id}.jpg"))
        axes[0, col].set_title(image_id, fontsize=10, color=INK)
        for r in (0, 1):
            axes[r, col].axis("off")
        ax = axes[2, col]
        centers = bins[:-1] + 4
        ax.bar(centers, b_hist, width=8, color=GREY, label="avant")
        ax.bar(centers, a_hist, width=8, color=ACCENT, alpha=0.85, label="après")
        ax.set_xlim(0, 255)
        ax.set_ylim(0, ymax)
        ax.set_xlabel(f"niveau de gris\nmoyenne {b_mean:.0f} → {a_mean:.0f}", fontsize=9)
        if col == 0:
            ax.set_ylabel("part des pixels")
        else:
            ax.set_yticklabels([])
    axes[0, 0].text(-0.08, 0.5, "Avant", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right",
                    fontsize=12, color=INK)
    axes[1, 0].text(-0.08, 0.5, "Après", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right",
                    fontsize=12, color=ACCENT)
    axes[2, 0].legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle(f"Le {french_date(day)}, {len(ids)} images sont assombries : luminosité moyenne "
                 f"{all_before:.0f} → {all_after:.0f}", fontsize=13, color=INK, y=0.995)
    fig.text(0.5, -0.005, f"Moyennes calculées sur les {len(ids)} images S1 ; {len(chosen)} exemples tirés au hasard "
             "(graine 42), même échelle avant/après.", ha="center", fontsize=9, color="#6B7080")
    fig.tight_layout()
    path = OUT / "s1_avant_apres.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
# Figure 2 : ECDF du flou par caméra
# ----------------------------------------------------------------------
def figure_ecdf(feat: pd.DataFrame) -> Path:
    log_blur = np.log10(feat["blur_score"].clip(lower=1e-3))
    by_cam = {c: np.sort(log_blur[feat["source_camera"] == c].to_numpy()) for c in sorted(feat["source_camera"].unique())}
    medians = {c: float(np.median(v)) for c, v in by_cam.items()}
    focus = min(medians, key=medians.get)                      # caméra la plus floue (choisie sur les données)
    rest = log_blur[feat["source_camera"] != focus]
    ratio = 10 ** (float(np.median(rest)) - medians[focus])

    fig, ax = plt.subplots(figsize=(8.5, 5))
    styles = ["-", "--", ":", "-."]
    n_other = 0
    for cam, values in by_cam.items():
        y = np.arange(1, len(values) + 1) / len(values)
        if cam == focus:
            ax.plot(values, y, color=ACCENT, lw=3)
            ax.annotate(f"caméra {cam}", (values[int(0.6 * len(values))], 0.6), xytext=(8, -4),
                        textcoords="offset points", color=ACCENT, fontsize=12, fontweight="bold")
        else:
            ax.plot(values, y, color=GREY, lw=2, ls=styles[n_other % len(styles)])
            level = (0.25, 0.5, 0.75)[n_other % 3]          # niveaux différents : les étiquettes ne se chevauchent pas
            ax.annotate(f"caméra {cam}", (values[int(level * len(values))], level), xytext=(8, -3),
                        textcoords="offset points", color="#6B7080", fontsize=10)
            n_other += 1
    ax.axhline(0.5, color="#D5D8E0", lw=1, zorder=0)
    ax.set_xlabel("log10(blur_score)   (bas = flou)")
    ax.set_ylabel("part des images en dessous de x")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Le blur_score médian de la caméra {focus} est {ratio:.0f} fois plus bas que celui des autres",
                 loc="left", fontsize=12, color=INK)
    fig.text(0.01, -0.02, "Courbe cumulée (ECDF) : aucun choix de classes. Caméras comparées sur toutes leurs images.",
             fontsize=9, color="#6B7080")
    path = OUT / "flou_ecdf_par_camera.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
# Figure 3 : corrélation de Spearman entre les trois mesures
# ----------------------------------------------------------------------
def figure_correlation(feat: pd.DataFrame) -> Path:
    d = pd.DataFrame({
        "luminosité": feat["brightness"],
        "contraste": feat["contrast"],
        "log10 flou": np.log10(feat["blur_score"].clip(lower=1e-3)),
    })
    corr = d.corr(method="spearman")
    off = corr.where(~np.eye(len(corr), dtype=bool)).abs()
    r_max = float(np.nanmax(off.to_numpy()))
    print("Corrélation de Spearman :")
    print(corr.round(2).to_string())

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if abs(v) > 0.6 else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="ρ de Spearman")
    message = "Les trois mesures sont peu redondantes" if r_max < 0.5 else "Des mesures sont corrélées : à examiner"
    ax.set_title(f"{message} (|ρ| maximal = {r_max:.2f})", loc="left", fontsize=11, color=INK)
    fig.text(0.01, -0.02, f"Spearman, calculé sur les {len(feat)} images, y compris les images plantées.",
             fontsize=8.5, color="#6B7080")
    path = OUT / "correlation_spearman.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feat = pd.read_csv(DATA / "features.csv")
    truth = pd.read_csv(DATA / "ground_truth.csv")
    for path in (figure_s1(feat, truth), figure_ecdf(feat), figure_correlation(feat)):
        print("Figure écrite :", path)


if __name__ == "__main__":
    main()
