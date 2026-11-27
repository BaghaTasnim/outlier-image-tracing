"""
01_sample_imagenette.py  (étape 3 : échantillonnage)
-----------------------------------------------------
Télécharge Imagenette (version 320 px, ≈ 326 Mo), puis construit un échantillon
stratifié et mélangé d'images, avec une graine fixée pour la reproductibilité.

Sorties (dans le dossier data/) :
  data/originals/img_XXXX.jpg   copies des images échantillonnées (jamais modifiées)
  data/sample.csv               image_id, label, source_file, width, height, mode
  data/decisions_log.md         journal des choix (à compléter à chaque étape)

Utilisation :
  python 01_sample_imagenette.py
  python 01_sample_imagenette.py --src chemin/vers/imagenette2-320   # sans téléchargement

Dépendances : numpy, pandas, pillow (déjà installés dans le .venv).
"""

import argparse
import shutil
import tarfile
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# ----------------------------------------------------------------------
# Paramètres
# ----------------------------------------------------------------------
SEED = 42
N_PER_CLASS = 300            # 10 classes x 300 = 3 000 images
URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
DATA = Path("data")
RAW = DATA / "raw"
ORIGINALS = DATA / "originals"

# Identifiants WordNet -> noms de classes (mêmes noms que dans make_mock_data.py)
WNID_TO_NAME = {
    "n01440764": "tench",
    "n02102040": "english_springer",
    "n02979186": "cassette_player",
    "n03000684": "chain_saw",
    "n03028079": "church",
    "n03394916": "french_horn",
    "n03417042": "garbage_truck",
    "n03425413": "gas_pump",
    "n03445777": "golf_ball",
    "n03888257": "parachute",
}


def download_and_extract() -> Path:
    """Télécharge et extrait l'archive. Reprend sans refaire si déjà présent."""
    RAW.mkdir(parents=True, exist_ok=True)
    extracted = RAW / "imagenette2-320"
    if extracted.exists():
        print(f"Archive déjà extraite : {extracted}")
        return extracted

    archive = RAW / "imagenette2-320.tgz"
    if not archive.exists():
        part = archive.with_suffix(".tgz.part")
        print(f"Téléchargement (≈ 326 Mo) : {URL}")

        def progress(blocks, block_size, total):
            if total > 0:
                pct = min(100, blocks * block_size * 100 / total)
                print(f"\r  {pct:5.1f} %", end="", flush=True)

        urllib.request.urlretrieve(URL, part, reporthook=progress)
        part.rename(archive)  # renommé seulement si le téléchargement est complet
        print()

    print("Extraction...")
    with tarfile.open(archive) as tar:
        tar.extractall(RAW, filter="data")
    return extracted


def sample_images(src: Path, rng: np.random.Generator) -> pd.DataFrame:
    """Échantillon stratifié par classe, puis mélange global, puis attribution des identifiants."""
    rows = []
    for wnid, name in WNID_TO_NAME.items():
        files = sorted((src / "train" / wnid).glob("*.JPEG"))
        if len(files) < N_PER_CLASS:
            raise SystemExit(f"Classe {name} : {len(files)} images seulement, {N_PER_CLASS} demandées.")
        chosen = rng.choice(len(files), size=N_PER_CLASS, replace=False)
        rows += [(name, files[i]) for i in chosen]

    df = pd.DataFrame(rows, columns=["label", "path"])
    # Mélange global AVANT d'attribuer les identifiants : image_id ne doit pas révéler la classe.
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    df.insert(0, "image_id", [f"img_{i:04d}" for i in range(1, len(df) + 1)])
    return df


def copy_and_measure(df: pd.DataFrame) -> pd.DataFrame:
    ORIGINALS.mkdir(parents=True, exist_ok=True)
    widths, heights, modes = [], [], []
    for row in df.itertuples():
        dest = ORIGINALS / f"{row.image_id}.jpg"
        shutil.copyfile(row.path, dest)
        with Image.open(dest) as img:
            img.verify()                      # détecte les fichiers corrompus
        with Image.open(dest) as img:         # verify() invalide l'objet : on rouvre
            widths.append(img.width)
            heights.append(img.height)
            modes.append(img.mode)
    out = df.copy()
    out["source_file"] = out["path"].map(lambda p: Path(p).name)
    out["width"], out["height"], out["mode"] = widths, heights, modes
    return out[["image_id", "label", "source_file", "width", "height", "mode"]]


def write_log(sample: pd.DataFrame) -> None:
    log = DATA / "decisions_log.md"
    new = not log.exists()
    with open(log, "a", encoding="utf-8") as f:
        if new:
            f.write("# Journal de décisions (données)\n")
        f.write(
            f"\n## Étape 3 : échantillonnage ({datetime.now():%Y-%m-%d %H:%M})\n"
            f"- Source : Imagenette 320 px, partition `train` uniquement.\n"
            f"- Échantillon stratifié : {N_PER_CLASS} images par classe, {len(sample)} au total.\n"
            f"- Graine aléatoire : {SEED}. Mélange global avant attribution des `image_id`.\n"
            f"- Images originales conservées intactes dans `data/originals/`.\n"
            f"- Modes d'image : {sample['mode'].value_counts().to_dict()}\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", help="Dossier imagenette2-320 déjà extrait (évite le téléchargement).")
    args = parser.parse_args()

    src = Path(args.src) if args.src else download_and_extract()
    rng = np.random.default_rng(SEED)

    sample = copy_and_measure(sample_images(src, rng))
    DATA.mkdir(exist_ok=True)
    sample.to_csv(DATA / "sample.csv", index=False)
    write_log(sample)

    print(f"\nÉchantillon : {len(sample)} images -> {DATA / 'sample.csv'}")
    print("\nImages par classe :")
    print(sample["label"].value_counts().sort_index().to_string())
    print("\nModes d'image (RGB attendu ; L = niveaux de gris) :")
    print(sample["mode"].value_counts().to_string())
    print(f"\nTailles : largeur {sample['width'].min()}-{sample['width'].max()} px, "
          f"hauteur {sample['height'].min()}-{sample['height'].max()} px")


if __name__ == "__main__":
    main()
