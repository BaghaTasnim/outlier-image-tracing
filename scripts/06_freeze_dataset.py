"""
06_freeze_dataset.py  (étape 8 : validation, gel et documentation du jeu v1)
-----------------------------------------------------------------------------
Entrées : data/features.csv, data/ground_truth.csv, data/metadata.csv, data/images/
Sorties : data/ground_truth.csv      (expected_view de S3 : C2 -> C3 ; copie dans ground_truth_v0.csv)
          data/data_dictionary.csv
          data/MANIFEST.json         (SHA-256 + effectifs : preuve que le jeu n'a pas changé)
          data/README.md
          data/decisions_log.md      (section « Étape 8 » remplacée à chaque exécution)

Le script s'arrête avec un message d'erreur si une vérification échoue : on ne gèle pas un jeu invalide.

Utilisation : python 06_freeze_dataset.py
"""

import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
SEED = 42
VERSION = "v1"
COLUMNS = ["image_id", "filepath", "label", "width", "height", "brightness", "contrast",
           "blur_score", "upload_date", "source_camera", "emb_x", "emb_y"]
S3_NEW_VIEW = "C3"       # décision : l'embedding ne forme pas un îlot unique (voir decisions_log)

DICTIONARY = [
    ("image_id", "texte", "-", "Identifiant unique, clé commune à tous les fichiers et fonctions", "attribué"),
    ("filepath", "texte", "-", "Chemin de l'image de travail (après injection des anomalies)", "attribué"),
    ("label", "texte", "-", "Classe Imagenette (10 classes)", "source (Imagenette)"),
    ("width", "entier", "pixels", "Largeur de l'image de travail", "mesurée"),
    ("height", "entier", "pixels", "Hauteur de l'image de travail", "mesurée"),
    ("brightness", "décimal", "0 à 255", "Moyenne des niveaux de gris", "mesurée"),
    ("contrast", "décimal", "niveaux de gris", "Écart-type des niveaux de gris", "mesurée"),
    ("blur_score", "décimal", "sans unité", "Variance du laplacien 4-voisins ; plus c'est bas, plus l'image est floue", "mesurée"),
    ("upload_date", "date AAAA-MM-JJ", "-", "Date d'envoi. SYNTHÉTIQUE : tirée au hasard, indépendante du contenu", "simulée"),
    ("source_camera", "texte (A, B, C, D)", "-", "Caméra d'origine. SYNTHÉTIQUE : tirée au hasard, indépendante du contenu", "simulée"),
    ("emb_x", "décimal", "arbitraire", "Axe 1 de la projection {method} des vecteurs ResNet-18 (distances non interprétables)", "calculée"),
    ("emb_y", "décimal", "arbitraire", "Axe 2 de la projection {method}", "calculée"),
]


def embedding_method() -> str:
    """Nom de la projection, écrit par 04_embedding.py (évite de l'écrire en dur ici)."""
    path = DATA / "embedding_method.json"
    if not path.exists():
        sys.exit("ÉCHEC : data/embedding_method.json absent. Relance 04_embedding.py avant de geler le jeu.")
    return json.loads(path.read_text(encoding="utf-8"))["name"]


def blur_auc(feat: pd.DataFrame, truth: pd.DataFrame) -> float:
    """AUC du blur_score pour séparer la caméra fautive (S3) des autres, calculée sur les données."""
    cam = feat.loc[feat["image_id"].isin(truth.loc[truth["scenario_id"] == "S3", "image_id"]), "source_camera"].mode()[0]
    values = np.log10(feat["blur_score"].clip(lower=1e-3))
    inside = feat["source_camera"] == cam
    ranks = values.rank()
    n1, n2 = int(inside.sum()), int((~inside).sum())
    u = ranks[inside].sum() - n1 * (n1 + 1) / 2
    return float(1 - u / (n1 * n2))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def replace_log_section(log_path: Path, title: str, body: str) -> None:
    text = log_path.read_text(encoding="utf-8") if log_path.exists() else "# Journal de décisions (données)\n"
    text = re.sub(rf"\n## {re.escape(title)}.*?(?=\n## |\Z)", "", text, flags=re.S)
    log_path.write_text(text.rstrip("\n") + f"\n\n## {title} ({datetime.now():%Y-%m-%d %H:%M})\n" + body,
                        encoding="utf-8")


def validate(feat: pd.DataFrame, truth: pd.DataFrame) -> list:
    errors = []
    if list(feat.columns) != COLUMNS:
        errors.append(f"colonnes inattendues : {list(feat.columns)}")
    if not feat["image_id"].is_unique:
        errors.append("image_id non unique")
    if feat.isna().any().any():
        errors.append("valeurs manquantes dans features.csv")
    missing = [p for p in feat["filepath"] if not Path(p).exists()]
    if missing:
        errors.append(f"{len(missing)} images introuvables (ex. {missing[0]})")
    unknown = set(truth["image_id"]) - set(feat["image_id"])
    if unknown:
        errors.append(f"{len(unknown)} image_id de la vérité terrain absents de features.csv")
    s3 = set(truth.loc[truth["scenario_id"] == "S3", "image_id"])
    cam_b = set(feat.loc[feat["source_camera"] == "B", "image_id"])
    if s3 != cam_b:
        errors.append("S3 ne correspond pas exactement à la caméra B")
    if set(truth["role"]) - {"culprit", "diffuse"}:
        errors.append("role inattendu dans la vérité terrain")
    return errors


def write_readme(feat: pd.DataFrame, truth: pd.DataFrame, manifest: dict, method: str) -> None:
    counts = truth.groupby(["scenario_id", "role"]).size()
    def n(s): return int(truth["scenario_id"].eq(s).sum())
    s1_day = feat.loc[feat["image_id"].isin(truth.loc[truth["scenario_id"] == "S1", "image_id"]), "upload_date"].mode()[0]
    ctrl_day = feat.loc[feat["image_id"].isin(truth.loc[truth["scenario_id"] == "CTRL", "image_id"]), "upload_date"].mode()[0]
    text = f"""# Jeu de données du projet (version {VERSION})

Projet : « Un outlier dans un graphique agrégé : comment retrouver les images responsables ? »

## Contenu
- {len(feat)} images Imagenette (320 px), {feat['label'].nunique()} classes, {int(feat['label'].value_counts().iloc[0])} images par classe, partition `train`, graine {SEED}.
- `features.csv` : une ligne par image, clé `image_id` (voir `data_dictionary.csv`).
- `ground_truth.csv` : une ligne par image plantée (`scenario_id`, `role`, `expected_view`). **À ne jamais utiliser comme variable de l'outil** : réservé à l'évaluation.
- `images/` : images de travail (après injection). `originals/` : images d'origine, jamais modifiées.
- `MANIFEST.json` : empreintes SHA-256 et effectifs, pour vérifier que le jeu n'a pas changé.

## Anomalies plantées
| Scénario | Ce qui est planté | Images | Rôle | Vue attendue |
|---|---|---|---|---|
| S1 | {s1_day} : une part des images du jour est assombrie | {n('S1')} | culprit | C1 (série temporelle) |
| S3 | caméra B : images réduites, floues et très compressées | {n('S3')} | culprit | C3 (blur par caméra) ; C2 en cross-view |
| CTRL | {ctrl_day} : toutes les images du jour légèrement éclaircies, aucune n'est « la cause » | {n('CTRL')} | diffuse | C1 (l'outil doit répondre « pas de cause unique ») |

{int(truth['image_id'].duplicated().sum())} image(s) appartiennent à deux scénarios.

## Reproduire
```
python 01_sample_imagenette.py
python 02_simulate_and_inject.py
python 03_extract_features.py
python 04_embedding.py
python 06_freeze_dataset.py
```
Graine 42 partout. Les empreintes de `MANIFEST.json` permettent de comparer deux exécutions.

## Limites à connaître
- `upload_date` et `source_camera` sont **synthétiques** (tirés au hasard) ; les anomalies sont plantées, pas observées.
- Les images modifiées sont ré-encodées en JPEG : ne pas utiliser le format ou la taille de fichier comme variable.
- L'embedding (ResNet-18 + {method}) range les images surtout par contenu : S3 y forme des sous-groupes en bordure des classes, pas un îlot unique. Les distances {method} ne sont pas interprétables.
- 3 000 images, une seule graine : les résultats ne sont pas testés sur d'autres tirages.

## Source et licence
Imagenette, Jeremy Howard (fast.ai), dépôt sous licence Apache 2.0 ; les images proviennent d'ImageNet. Usage académique uniquement.
"""
    (DATA / "README.md").write_text(text.replace("{method}", method), encoding="utf-8")


def main() -> None:
    feat = pd.read_csv(DATA / "features.csv")
    truth = pd.read_csv(DATA / "ground_truth.csv")

    errors = validate(feat, truth)
    if errors:
        print("ÉCHEC : le jeu n'est pas gelé.")
        for e in errors:
            print("  -", e)
        sys.exit(1)

    method = embedding_method()
    auc = blur_auc(feat, truth)

    # Changement de vue attendue pour S3 (copie de sécurité, une seule fois)
    backup = DATA / "ground_truth_v0.csv"
    if not backup.exists():
        truth.to_csv(backup, index=False)
    truth.loc[truth["scenario_id"] == "S3", "expected_view"] = S3_NEW_VIEW
    truth.to_csv(DATA / "ground_truth.csv", index=False)

    dictionary = [(c, t, u, d.replace("{method}", method), o) for c, t, u, d, o in DICTIONARY]
    pd.DataFrame(dictionary, columns=["column", "type", "unit", "description", "origin"]).to_csv(
        DATA / "data_dictionary.csv", index=False, encoding="utf-8")

    manifest = {
        "version": VERSION,
        "seed": SEED,
        "created": datetime.now().isoformat(timespec="seconds"),
        "n_images": int(len(feat)),
        "embedding_method": method,
        "s3_blur_auc": round(auc, 3),
        "scenario_counts": {f"{s}/{r}": int(c) for (s, r), c in truth.groupby(["scenario_id", "role"]).size().items()},
        "sha256": {name: sha256(DATA / name) for name in
                   ["features.csv", "ground_truth.csv", "metadata.csv", "sample.csv"] if (DATA / name).exists()},
    }
    (DATA / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    write_readme(feat, truth, manifest, method)

    replace_log_section(
        DATA / "decisions_log.md", "Étape 8 : gel du jeu v1",
        f"- Vérifications passées : colonnes, unicité de image_id, valeurs manquantes, images présentes, "
        f"cohérence de la vérité terrain (S3 = caméra B).\n"
        f"- Décision : `expected_view` de S3 passe de C2 à {S3_NEW_VIEW}. Raison : le contrôle visuel de "
        f"l'embedding ({method}) montre des sous-groupes en bordure des classes, pas un îlot unique ; le flou "
        f"par caméra (AUC {auc:.3f}, calculée sur les données) est la vue la plus fiable. L'embedding sert au cross-view. "
        f"Ancienne version : ground_truth_v0.csv.\n"
        f"- Jeu {VERSION} gelé : empreintes dans MANIFEST.json.\n",
    )

    print("Jeu gelé :", VERSION)
    print(f"  {len(feat)} images ; scénarios :", manifest["scenario_counts"])
    print("  Fichiers écrits : data_dictionary.csv, MANIFEST.json, README.md, ground_truth.csv (S3 -> C3)")
    print("  Sauvegarde de l'ancienne vérité terrain : ground_truth_v0.csv")
    print(f"  Projection de l'embedding : {method} ; AUC du flou pour S3 : {auc:.3f}")


if __name__ == "__main__":
    main()
