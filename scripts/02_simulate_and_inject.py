"""
02_simulate_and_inject.py  (étapes 4 et 5, version 2)
------------------------------------------------------
Étape 4 : simule les métadonnées `upload_date` et `source_camera` (SYNTHÉTIQUES).
Étape 5 : plante les anomalies sur des COPIES des images (les originaux restent intacts),
          en calibrant leur force pour qu'elles dépassent le bruit naturel.

Entrées : data/sample.csv, data/originals/img_XXXX.jpg      (produits par l'étape 3)
Sorties : data/images/img_XXXX.jpg    images de travail (copies, certaines modifiées)
          data/metadata.csv           image_id, upload_date, source_camera
          data/ground_truth.csv       image_id, scenario_id, role, expected_view
          data/decisions_log.md       (section 4-5 remplacée à chaque exécution)

Scénarios plantés
  S1    un jour précis : une part des images est assombrie        -> pic dans C1 (série temporelle)
  S3    une caméra précise : images floues, petites, très compressées -> îlot dans C2 / queue dans C3
  CTRL  un autre jour : TOUTES les images sont un peu plus claires -> outlier SANS cause unique

Nouveauté v2 : le tirage des jours est refait (graine déterministe) tant qu'un jour NATUREL
présente déjà une luminosité moyenne aberrante (|z robuste| > 2.5). Sans cela, un outlier non
planifié pourrait apparaître dans C1 et brouiller l'évaluation.

Utilisation :  python 02_simulate_and_inject.py
Dépendances : numpy, pandas, pillow (déjà installés).
"""

import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

# ----------------------------------------------------------------------
# Paramètres
# ----------------------------------------------------------------------
SEED = 42
DATA = Path("data")
ORIGINALS = DATA / "originals"
IMAGES = DATA / "images"

START_DATE = "2026-10-01"
N_DAYS = 30
CAMERAS = ["A", "B", "C", "D"]
CAMERA_SHARES = [0.35, 0.15, 0.30, 0.20]

# Tirage équilibré : on rejette les tirages où un jour naturel est déjà aberrant
NATURAL_MAX_Z = 2.5
MAX_ATTEMPTS = 500

# S1 : la part d'images assombries est CALIBRÉE automatiquement (la plus petite qui donne z <= cible)
S1_DAY = "2026-10-18"
S1_FACTOR = 0.40                      # valeurs de pixels multipliées par ce facteur
S1_SHARES = np.arange(0.10, 0.551, 0.05)
S1_TARGET_Z = -4.0

# CTRL : décalage additif CALIBRÉ (le plus petit qui donne z >= cible)
CTRL_DAY = "2026-10-07"
CTRL_SHIFTS = range(4, 61)
CTRL_TARGET_Z = 3.5

# S3 : caméra défectueuse
S3_CAMERA = "B"
S3_SHORT_SIDE = 160                   # le petit côté passe de 320 à 160 px
S3_BLUR_RADIUS = 2.0
S3_JPEG_QUALITY = 70
CLEAN_JPEG_QUALITY = 95


def robust_z(values: pd.Series) -> pd.Series:
    """Z-score robuste : (x - médiane) / (1.4826 * MAD)."""
    med = values.median()
    mad = (values - med).abs().median()
    return (values - med) / (1.4826 * mad) if mad > 0 else values * 0.0


# ----------------------------------------------------------------------
# Étape 4 : métadonnées simulées
# ----------------------------------------------------------------------
def simulate_metadata(sample: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Jours et caméras répartis de façon équilibrée, puis permutés au hasard.
    Ils sont donc indépendants du contenu des images et de leur classe."""
    n = len(sample)
    dates = pd.date_range(START_DATE, periods=N_DAYS).strftime("%Y-%m-%d").to_numpy()
    per_day = n // N_DAYS
    day_col = np.repeat(dates, per_day)
    if len(day_col) < n:
        day_col = np.concatenate([day_col, rng.choice(dates, n - len(day_col))])

    counts = [int(round(s * n)) for s in CAMERA_SHARES]
    counts[-1] += n - sum(counts)
    cam_col = np.repeat(CAMERAS, counts)

    return pd.DataFrame({
        "image_id": sample["image_id"].to_numpy(),
        "upload_date": rng.permutation(day_col),
        "source_camera": rng.permutation(cam_col),
    })


def daily_means(bright: np.ndarray, meta: pd.DataFrame) -> pd.Series:
    return pd.Series(bright).groupby(meta["upload_date"].to_numpy()).mean()


def draw_balanced_assignment(sample, bright, rng):
    """Tire jours et caméras ; rejette les tirages où un jour naturel dépasse |z| > NATURAL_MAX_Z."""
    best = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        meta = simulate_metadata(sample, rng)
        zmax = float(robust_z(daily_means(bright, meta)).abs().max())
        if best is None or zmax < best[2]:
            best = (meta, attempt, zmax)
        if zmax <= NATURAL_MAX_Z:
            return meta, attempt, zmax, True
    return best[0], best[1], best[2], False


# ----------------------------------------------------------------------
# Calibration des anomalies (sur les images ORIGINALES)
# ----------------------------------------------------------------------
def gray_array(image_id: str) -> np.ndarray:
    with Image.open(ORIGINALS / f"{image_id}.jpg") as img:
        return np.asarray(img.convert("L"), dtype=np.float64)


def calibrate_s1(meta, bright, daily, rng):
    day_pos = np.flatnonzero((meta["upload_date"] == S1_DAY).to_numpy())
    order = rng.permutation(day_pos)
    share, z, k = None, None, 0
    for share in S1_SHARES:
        k = int(round(share * len(day_pos)))
        chosen = order[:k]
        new_mean = (bright[day_pos].sum() - (1 - S1_FACTOR) * bright[chosen].sum()) / len(day_pos)
        d = daily.copy()
        d[S1_DAY] = new_mean
        z = robust_z(d)[S1_DAY]
        if z <= S1_TARGET_Z:
            break
    return order[:k], float(share), float(z), bool(z <= S1_TARGET_Z)


def calibrate_ctrl(meta, daily_after_s1):
    day_ids = meta.loc[meta["upload_date"] == CTRL_DAY, "image_id"].tolist()
    grays = [gray_array(i) for i in day_ids]
    shift, z = None, None
    for shift in CTRL_SHIFTS:
        new_mean = float(np.mean([np.clip(g + shift, 0, 255).mean() for g in grays]))
        d = daily_after_s1.copy()
        d[CTRL_DAY] = new_mean
        z = robust_z(d)[CTRL_DAY]
        if z >= CTRL_TARGET_Z:
            break
    return int(shift), float(z), bool(z >= CTRL_TARGET_Z)


# ----------------------------------------------------------------------
# Étape 5 : fabrication des images de travail
# ----------------------------------------------------------------------
def build_image(image_id: str, s3: bool, s1: bool, ctrl_shift: int) -> None:
    src, dst = ORIGINALS / f"{image_id}.jpg", IMAGES / f"{image_id}.jpg"
    if not (s3 or s1 or ctrl_shift):
        shutil.copyfile(src, dst)              # image non plantée : copie octet par octet
        return
    with Image.open(src) as im:
        img = im.convert("RGB")
    if s3:                                     # basse résolution + flou + forte compression
        w, h = img.size
        scale = S3_SHORT_SIDE / min(w, h)
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
        img = img.filter(ImageFilter.GaussianBlur(S3_BLUR_RADIUS))
    if s1 or ctrl_shift:
        arr = np.asarray(img, dtype=np.float32)
        arr = arr * S1_FACTOR if s1 else arr + ctrl_shift
        img = Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8))
    img.save(dst, quality=S3_JPEG_QUALITY if s3 else CLEAN_JPEG_QUALITY)


def replace_log_section(log_path: Path, title: str, body: str) -> None:
    """Remplace la section du journal portant ce titre (évite les doublons si on relance)."""
    text = log_path.read_text(encoding="utf-8") if log_path.exists() else "# Journal de décisions (données)\n"
    text = re.sub(rf"\n## {re.escape(title)}.*?(?=\n## |\Z)", "", text, flags=re.S)
    log_path.write_text(text.rstrip("\n") + f"\n\n## {title} ({datetime.now():%Y-%m-%d %H:%M})\n" + body,
                        encoding="utf-8")


def main() -> None:
    sample = pd.read_csv(DATA / "sample.csv")
    rng = np.random.default_rng(SEED)

    # ---- Luminosité naturelle des images originales (sert au tirage et à la calibration)
    print("Mesure de la luminosité des originaux (quelques dizaines de secondes)...")
    bright = np.array([gray_array(i).mean() for i in sample["image_id"]])

    # ---- Étape 4
    meta, attempt, natural_max, balanced = draw_balanced_assignment(sample, bright, rng)
    daily = daily_means(bright, meta)
    print(f"\nÉtape 4 : métadonnées simulées pour {len(meta)} images")
    print("  Images par jour   : min", meta["upload_date"].value_counts().min(),
          "| max", meta["upload_date"].value_counts().max())
    print("  Images par caméra :", meta["source_camera"].value_counts().sort_index().to_dict())
    print(f"  Tirage retenu : n° {attempt} (|z| naturel max = {natural_max:.2f}, seuil {NATURAL_MAX_Z}) "
          f"{'OK' if balanced else 'ATTENTION : seuil non atteint, meilleur tirage conservé'}")
    if attempt > 50:
        print("  Remarque : beaucoup de tirages rejetés -> les moyennes journalières sont très serrées.")

    # ---- Calibration S1 puis CTRL
    s1_pos, s1_share, s1_z, s1_ok = calibrate_s1(meta, bright, daily, rng)
    day_pos = np.flatnonzero((meta["upload_date"] == S1_DAY).to_numpy())
    daily_after_s1 = daily.copy()
    daily_after_s1[S1_DAY] = (bright[day_pos].sum() - (1 - S1_FACTOR) * bright[s1_pos].sum()) / len(day_pos)
    ctrl_shift, ctrl_z, ctrl_ok = calibrate_ctrl(meta, daily_after_s1)

    s1_ids = set(meta.loc[s1_pos, "image_id"])
    s3_ids = set(meta.loc[meta["source_camera"] == S3_CAMERA, "image_id"])
    ctrl_ids = set(meta.loc[meta["upload_date"] == CTRL_DAY, "image_id"])

    # ---- Étape 5 : écriture des images de travail
    IMAGES.mkdir(parents=True, exist_ok=True)
    print("\nÉtape 5 : fabrication des images de travail...")
    for n, image_id in enumerate(meta["image_id"], start=1):
        build_image(image_id, image_id in s3_ids, image_id in s1_ids,
                    ctrl_shift if image_id in ctrl_ids else 0)
        if n % 500 == 0:
            print(f"  {n} / {len(meta)}")

    # ---- Vérité terrain
    rows = [(i, "S1", "culprit", "C1") for i in sorted(s1_ids)]
    rows += [(i, "S3", "culprit", "C2") for i in sorted(s3_ids)]
    rows += [(i, "CTRL", "diffuse", "C1") for i in sorted(ctrl_ids)]
    truth = pd.DataFrame(rows, columns=["image_id", "scenario_id", "role", "expected_view"])

    meta.to_csv(DATA / "metadata.csv", index=False)
    truth.to_csv(DATA / "ground_truth.csv", index=False)

    replace_log_section(
        DATA / "decisions_log.md", "Étapes 4-5 : métadonnées simulées et anomalies",
        f"- Jours ({N_DAYS}) et caméras {CAMERAS} répartis de façon équilibrée puis permutés au hasard "
        f"(graine {SEED}) : indépendants du contenu. Métadonnées SYNTHÉTIQUES.\n"
        f"- Tirage n° {attempt} retenu : on rejette les tirages où un jour naturel a déjà |z robuste| > "
        f"{NATURAL_MAX_Z} (|z| naturel max retenu : {natural_max:.2f}), pour éviter un outlier non planifié.\n"
        f"- S1 : {S1_DAY}, {len(s1_ids)} images sur {len(day_pos)} assombries (pixels x {S1_FACTOR}). "
        f"Part calibrée automatiquement : {s1_share:.0%}. z prévu = {s1_z:.2f} (cible <= {S1_TARGET_Z}).\n"
        f"- S3 : caméra {S3_CAMERA} ({len(s3_ids)} images) : petit côté {S3_SHORT_SIDE} px, flou gaussien "
        f"{S3_BLUR_RADIUS}, JPEG qualité {S3_JPEG_QUALITY}.\n"
        f"- CTRL : {CTRL_DAY}, toutes les images ({len(ctrl_ids)}) éclaircies de +{ctrl_shift}. "
        f"z prévu = {ctrl_z:.2f} (cible >= {CTRL_TARGET_Z}). Aucune image n'est la cause.\n"
        f"- Les images modifiées sont ré-encodées en JPEG : ne pas utiliser le format ou la taille de "
        f"fichier comme variable de détection.\n",
    )

    # ---- Bilan
    print("\n" + "=" * 60)
    print("BILAN")
    print("=" * 60)
    print(f"Images de travail : {len(list(IMAGES.glob('*.jpg')))} dans {IMAGES}")
    print(truth.groupby(["scenario_id", "role"]).size().to_string())
    print(f"Images dans deux scénarios : {truth['image_id'].duplicated().sum()}")
    print(f"\nJours naturels : |z| max = {natural_max:.2f} (tirage n° {attempt})  "
          f"{'OK' if balanced else 'ATTENTION'}")
    print(f"S1   {S1_DAY} : part {s1_share:.0%} ({len(s1_ids)} images), z prévu = {s1_z:+.2f}  "
          f"{'OK' if s1_ok else 'ATTENTION : cible non atteinte'}")
    print(f"CTRL {CTRL_DAY} : décalage +{ctrl_shift}, z prévu = {ctrl_z:+.2f}  "
          f"{'OK' if ctrl_ok else 'ATTENTION : cible non atteinte'}")
    print("(Les vraies valeurs seront mesurées à l'étape 6.)")


if __name__ == "__main__":
    main()
