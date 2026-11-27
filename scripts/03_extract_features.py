"""
03_extract_features.py  (étape 6 : mesure des variables)
---------------------------------------------------------
Mesure luminosité, contraste et flou sur les images de travail data/images/ (APRÈS injection),
assemble la table de variables et vérifie, sur les valeurs MESURÉES, que les anomalies sont visibles.

Entrées : data/sample.csv, data/metadata.csv, data/ground_truth.csv, data/images/
Sorties : data/features_no_embedding.csv   (embedding ajouté à l'étape 7 -> features.csv)
          data/decisions_log.md            (section « Étape 6 » remplacée à chaque exécution)

Variables (toutes mesurées sur l'image en niveaux de gris, convert("L"))
  brightness  moyenne des niveaux de gris (0 à 255)
  contrast    écart-type des niveaux de gris
  blur_score  variance du laplacien (plus c'est bas, plus l'image est floue)

Utilisation :  python 03_extract_features.py
Dépendances : numpy, pandas, pillow.
"""

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DATA = Path("data")
IMAGES = DATA / "images"

# Seuils de validation (sur valeurs mesurées)
S1_MAX_Z = -3.5
CTRL_MIN_Z = 3.0
NATURAL_MAX_Z = 2.5
S3_MIN_AUC = 0.95


def robust_z(values: pd.Series) -> pd.Series:
    med = values.median()
    mad = (values - med).abs().median()
    return (values - med) / (1.4826 * mad) if mad > 0 else values * 0.0


def laplacian_variance(gray: np.ndarray) -> float:
    """Variance du laplacien 4-voisins (mesure classique de netteté)."""
    lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
           - 4 * gray[1:-1, 1:-1])
    return float(lap.var())


def measure(path: Path) -> tuple:
    with Image.open(path) as img:
        width, height = img.size
        gray = np.asarray(img.convert("L"), dtype=np.float64)
    return width, height, gray.mean(), gray.std(), laplacian_variance(gray)


def auc_lower(values: pd.Series, in_group: pd.Series) -> float:
    """P(valeur d'une image du groupe < valeur d'une image hors groupe), par les rangs (Mann-Whitney)."""
    ranks = values.rank()
    n1, n2 = int(in_group.sum()), int((~in_group).sum())
    u = ranks[in_group].sum() - n1 * (n1 + 1) / 2
    return float(1 - u / (n1 * n2))


def replace_log_section(log_path: Path, title: str, body: str) -> None:
    text = log_path.read_text(encoding="utf-8") if log_path.exists() else "# Journal de décisions (données)\n"
    text = re.sub(rf"\n## {re.escape(title)}.*?(?=\n## |\Z)", "", text, flags=re.S)
    log_path.write_text(text.rstrip("\n") + f"\n\n## {title} ({datetime.now():%Y-%m-%d %H:%M})\n" + body,
                        encoding="utf-8")


def main() -> None:
    sample = pd.read_csv(DATA / "sample.csv")[["image_id", "label"]]
    meta = pd.read_csv(DATA / "metadata.csv")
    truth = pd.read_csv(DATA / "ground_truth.csv")

    print(f"Mesure de {len(meta)} images (quelques dizaines de secondes)...")
    rows = []
    for n, image_id in enumerate(meta["image_id"], start=1):
        rows.append((image_id, *measure(IMAGES / f"{image_id}.jpg")))
        if n % 500 == 0:
            print(f"  {n} / {len(meta)}")
    m = pd.DataFrame(rows, columns=["image_id", "width", "height", "brightness", "contrast", "blur_score"])

    feat = sample.merge(meta, on="image_id").merge(m, on="image_id")
    feat["filepath"] = "data/images/" + feat["image_id"] + ".jpg"
    for c in ["brightness", "contrast", "blur_score"]:
        feat[c] = feat[c].round(3)
    feat = feat[["image_id", "filepath", "label", "width", "height", "brightness", "contrast",
                 "blur_score", "upload_date", "source_camera"]].sort_values("image_id").reset_index(drop=True)
    feat.to_csv(DATA / "features_no_embedding.csv", index=False)

    # ---------------- Contrôles de qualité
    problems = []
    if not feat["image_id"].is_unique: problems.append("image_id non unique")
    if feat.isna().any().any(): problems.append("valeurs manquantes")
    if not feat["brightness"].between(0, 255).all(): problems.append("brightness hors [0, 255]")
    if (feat["contrast"] < 0).any() or (feat["blur_score"] < 0).any(): problems.append("valeur négative")

    # ---------------- Contrôle de visibilité (valeurs mesurées)
    s1_day = meta.loc[meta["image_id"].isin(truth.loc[truth["scenario_id"] == "S1", "image_id"]), "upload_date"].mode()[0]
    ctrl_day = meta.loc[meta["image_id"].isin(truth.loc[truth["scenario_id"] == "CTRL", "image_id"]), "upload_date"].mode()[0]
    s3_cam = meta.loc[meta["image_id"].isin(truth.loc[truth["scenario_id"] == "S3", "image_id"]), "source_camera"].mode()[0]

    z = robust_z(feat.groupby("upload_date")["brightness"].mean())
    others = z.drop([s1_day, ctrl_day]).abs()
    is_cam = feat["source_camera"] == s3_cam
    auc = auc_lower(feat["blur_score"], is_cam)
    med_cam, med_other = feat.loc[is_cam, "blur_score"].median(), feat.loc[~is_cam, "blur_score"].median()

    checks = [
        (f"S1   {s1_day} : z mesuré = {z[s1_day]:+.2f}  (attendu <= {S1_MAX_Z})", z[s1_day] <= S1_MAX_Z),
        (f"CTRL {ctrl_day} : z mesuré = {z[ctrl_day]:+.2f}  (attendu >= {CTRL_MIN_Z})", z[ctrl_day] >= CTRL_MIN_Z),
        (f"Autres jours : |z| max = {others.max():.2f}  (attendu <= {NATURAL_MAX_Z})", others.max() <= NATURAL_MAX_Z),
        (f"S3   caméra {s3_cam} : AUC du flou = {auc:.3f}  (attendu >= {S3_MIN_AUC}) ; "
         f"médiane blur_score {med_cam:.1f} contre {med_other:.1f}", auc >= S3_MIN_AUC),
    ]

    print("\n" + "=" * 60)
    print("BILAN ÉTAPE 6")
    print("=" * 60)
    print(f"Table : {len(feat)} lignes, {feat.shape[1]} colonnes -> {DATA / 'features_no_embedding.csv'}")
    print(feat[["width", "height", "brightness", "contrast", "blur_score"]].describe().loc[["min", "mean", "max"]].round(1).to_string())
    print("\nContrôle de visibilité (valeurs MESURÉES)")
    for text, ok in checks:
        print(f"  [{'OK' if ok else 'ATTENTION'}] {text}")
    print("\nJours les plus extrêmes (z robuste de la luminosité moyenne) :")
    print(z.reindex(z.abs().sort_values(ascending=False).index).head(5).round(2).to_string())
    if problems:
        print("\nPROBLÈMES :", "; ".join(problems))
    print("\nRésultat global :", "TOUT EST OK" if (all(ok for _, ok in checks) and not problems) else "A VÉRIFIER")

    replace_log_section(
        DATA / "decisions_log.md", "Étape 6 : variables mesurées",
        "- brightness / contrast / blur_score mesurés sur les images de travail, en niveaux de gris.\n"
        "- blur_score = variance du laplacien 4-voisins.\n"
        + "".join(f"- {t} -> {'OK' if ok else 'ATTENTION'}\n" for t, ok in checks),
    )


if __name__ == "__main__":
    main()
