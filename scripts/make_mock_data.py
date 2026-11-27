"""
make_mock_data.py
-----------------
Génère des données FACTICES qui respectent exactement le schéma du projet,
afin que toute l'équipe puisse développer avant que les vraies données existent.

Sorties :
  features_mock.csv       une ligne par image (schéma commun)
  ground_truth_mock.csv   une ligne par image plantée (S1, S3, CTRL)
  images/mock/*.jpg       (option --with-images) vignettes de substitution

Utilisation :
  python make_mock_data.py
  python make_mock_data.py --with-images      # nécessite Pillow

Dépendances : numpy, pandas (et Pillow pour --with-images).
Fonctionne à l'identique sur un ordinateur personnel et sur Google Colab.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Paramètres (à modifier ici uniquement)
# ----------------------------------------------------------------------
SEED = 42
N_IMAGES = 900
START_DATE = "2026-10-01"
N_DAYS = 30

CLASSES = [
    "tench", "english_springer", "cassette_player", "chain_saw", "church",
    "french_horn", "garbage_truck", "gas_pump", "golf_ball", "parachute",
]
CAMERAS = ["A", "B", "C", "D"]
CAMERA_PROBS = [0.35, 0.15, 0.30, 0.20]

# Scénarios plantés
S1_DAY = "2026-10-18"        # jour avec des images assombries
S1_SHARE = 0.30              # part des images du jour qui sont assombries
S1_BRIGHT_FACTOR = 0.35      # luminosité multipliée par ce facteur
S1_CONTRAST_FACTOR = 0.60

S3_CAMERA = "B"              # caméra qui envoie des images floues et petites
S3_BLUR_FACTOR = 0.12
S3_HEIGHT = 160

CTRL_DAY = "2026-10-07"      # jour « témoin » : décalage diffus, sans cause unique
CTRL_SHIFT = 17              # toutes les images du jour sont un peu plus claires


def robust_z(values: pd.Series) -> pd.Series:
    """Z-score robuste : (x - médiane) / (1.4826 * MAD)."""
    med = values.median()
    mad = (values - med).abs().median()
    return (values - med) / (1.4826 * mad)


def build_features(rng: np.random.Generator):
    n = N_IMAGES
    dates = pd.date_range(START_DATE, periods=N_DAYS).strftime("%Y-%m-%d")

    df = pd.DataFrame({
        "image_id": [f"img_{i:04d}" for i in range(1, n + 1)],
        "label": rng.choice(CLASSES, size=n),
        "upload_date": rng.choice(dates, size=n),
        "source_camera": rng.choice(CAMERAS, size=n, p=CAMERA_PROBS),
    })
    df["filepath"] = "images/mock/" + df["image_id"] + ".jpg"

    # Variables de base (indépendantes de la caméra et du jour)
    df["brightness"] = np.clip(rng.normal(115, 40, n), 0, 255)
    df["contrast"] = np.clip(rng.normal(55, 12, n), 5, None)
    df["blur_score"] = rng.lognormal(mean=np.log(300), sigma=0.5, size=n)
    df["height"] = 320
    df["width"] = rng.choice([320, 427, 480, 500], size=n)

    # Embedding 2D : un amas par classe, disposés sur un cercle
    angles = np.linspace(0, 2 * np.pi, len(CLASSES), endpoint=False)
    centers = {c: (8 * np.cos(a), 8 * np.sin(a)) for c, a in zip(CLASSES, angles)}
    cx = df["label"].map(lambda c: centers[c][0]).to_numpy()
    cy = df["label"].map(lambda c: centers[c][1]).to_numpy()
    df["emb_x"] = cx + rng.normal(0, 1.2, n)
    df["emb_y"] = cy + rng.normal(0, 1.2, n)

    truth_rows = []

    # --- S1 : un jour, une part des images est assombrie -------------
    day_idx = df.index[df["upload_date"] == S1_DAY]
    k = int(round(S1_SHARE * len(day_idx)))
    s1_idx = rng.choice(day_idx, size=k, replace=False)
    df.loc[s1_idx, "brightness"] *= S1_BRIGHT_FACTOR
    df.loc[s1_idx, "contrast"] *= S1_CONTRAST_FACTOR
    for i in s1_idx:
        truth_rows.append((df.at[i, "image_id"], "S1", "culprit", "C1"))

    # --- S3 : une caméra envoie des images floues et petites ----------
    s3_idx = df.index[df["source_camera"] == S3_CAMERA]
    df.loc[s3_idx, "blur_score"] *= S3_BLUR_FACTOR
    df.loc[s3_idx, "width"] = (df.loc[s3_idx, "width"] * S3_HEIGHT / 320).round().astype(int)
    df.loc[s3_idx, "height"] = S3_HEIGHT
    # Îlot dans l'embedding (dans les vraies données, il émergera des variables)
    df.loc[s3_idx, "emb_x"] = 22 + rng.normal(0, 1.0, len(s3_idx))
    df.loc[s3_idx, "emb_y"] = -16 + rng.normal(0, 1.0, len(s3_idx))
    for i in s3_idx:
        truth_rows.append((df.at[i, "image_id"], "S3", "culprit", "C2"))

    # --- Cas témoin : décalage diffus, aucune image n'est « la cause » ---
    ctrl_idx = df.index[df["upload_date"] == CTRL_DAY]
    df.loc[ctrl_idx, "brightness"] += CTRL_SHIFT
    for i in ctrl_idx:
        truth_rows.append((df.at[i, "image_id"], "CTRL", "diffuse", "C1"))

    df["brightness"] = df["brightness"].clip(0, 255).round(2)
    df["contrast"] = df["contrast"].round(2)
    df["blur_score"] = df["blur_score"].round(2)
    df["emb_x"] = df["emb_x"].round(3)
    df["emb_y"] = df["emb_y"].round(3)

    columns = [
        "image_id", "filepath", "label", "width", "height", "brightness",
        "contrast", "blur_score", "upload_date", "source_camera",
        "emb_x", "emb_y",
    ]
    features = df[columns].sort_values("image_id").reset_index(drop=True)
    truth = pd.DataFrame(
        truth_rows, columns=["image_id", "scenario_id", "role", "expected_view"]
    ).sort_values(["scenario_id", "image_id"]).reset_index(drop=True)
    return features, truth


def check_visibility(features: pd.DataFrame) -> None:
    """Vérifie que les anomalies dépassent le bruit naturel (z-score robuste)."""
    daily = features.groupby("upload_date")["brightness"].mean()
    z = robust_z(daily)
    print("\nContrôle de visibilité (z-score robuste de la luminosité moyenne par jour)")
    print(f"  Jour S1   ({S1_DAY}) : z = {z[S1_DAY]:+.2f}")
    print(f"  Jour CTRL ({CTRL_DAY}) : z = {z[CTRL_DAY]:+.2f}")
    others = z.drop([S1_DAY, CTRL_DAY]).abs()
    print(f"  Autres jours : |z| max = {others.max():.2f}")
    if abs(z[S1_DAY]) < 3:
        print("  ATTENTION : S1 est trop faible, augmenter S1_SHARE ou réduire S1_BRIGHT_FACTOR.")


def make_placeholder_images(features: pd.DataFrame, out_dir: Path) -> None:
    from PIL import Image, ImageDraw, ImageFilter  # import local : option facultative

    out_dir.mkdir(parents=True, exist_ok=True)
    for row in features.itertuples():
        gray = int(round(row.brightness))
        img = Image.new("RGB", (96, 96), (gray, gray, gray))
        draw = ImageDraw.Draw(img)
        text_color = (255, 255, 255) if gray < 128 else (0, 0, 0)
        draw.text((6, 6), row.image_id[-4:], fill=text_color)
        draw.text((6, 78), row.source_camera, fill=text_color)
        if row.blur_score < 80:
            img = img.filter(ImageFilter.GaussianBlur(2))
        img.save(out_dir / f"{row.image_id}.jpg", quality=85)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-images", action="store_true",
                        help="Génère aussi des vignettes de substitution (Pillow).")
    parser.add_argument("--out", default=".", help="Dossier de sortie.")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    features, truth = build_features(rng)

    features.to_csv(out / "features_mock.csv", index=False)
    truth.to_csv(out / "ground_truth_mock.csv", index=False)
    print(f"features_mock.csv      : {len(features)} lignes")
    print(f"ground_truth_mock.csv  : {len(truth)} lignes")
    print(truth.groupby(["scenario_id", "role"]).size().to_string())

    check_visibility(features)

    if args.with_images:
        make_placeholder_images(features, out / "images" / "mock")
        print(f"\nVignettes créées dans {out / 'images' / 'mock'}")


if __name__ == "__main__":
    main()
