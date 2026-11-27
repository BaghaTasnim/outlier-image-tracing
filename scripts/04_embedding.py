"""
04_embedding.py  (étape 7 : embedding 2D)
------------------------------------------
Extrait un vecteur de 512 valeurs par image avec un ResNet-18 pré-entraîné (ImageNet, gelé :
aucun entraînement), puis projette en 2D (t-SNE par défaut ; PCA ou UMAP en option).

Entrées : data/features_no_embedding.csv, data/ground_truth.csv, data/images/
Sorties : data/embeddings_512.npy   cache des vecteurs (évite de recalculer)
          data/embeddings_512.json  empreinte des images utilisées pour ce cache
          data/embedding_method.json  méthode de projection (lue par 06_freeze_dataset.py)
          data/features.csv         table finale = features_no_embedding + emb_x, emb_y
          data/decisions_log.md     (section « Étape 7 » remplacée à chaque exécution)

Installation (une seule fois, dans le .venv) :
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

Utilisation :
  python 04_embedding.py            # t-SNE (pip install scikit-learn) : méthode du jeu v1
  python 04_embedding.py --pca      # PCA (aucune dépendance en plus)
  python 04_embedding.py --umap     # UMAP (pip install umap-learn)
  python 04_embedding.py --recompute   # ignorer le cache des vecteurs
"""

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SEED = 42
DATA = Path("data")
IMAGES = DATA / "images"
CACHE = DATA / "embeddings_512.npy"
CACHE_META = DATA / "embeddings_512.json"
METHOD_FILE = DATA / "embedding_method.json"
BATCH = 64
K_NEIGHBORS = 10
MIN_ISLAND_PURITY = 0.90       # S3 : part des voisins qui sont aussi de la caméra B


def extract_vectors(image_ids) -> np.ndarray:
    import torch
    from torchvision import models, transforms

    torch.manual_seed(SEED)
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()          # on garde les 512 valeurs avant la classification
    model.eval()

    prep = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    out = []
    with torch.no_grad():
        for start in range(0, len(image_ids), BATCH):
            batch = []
            for image_id in image_ids[start:start + BATCH]:
                with Image.open(IMAGES / f"{image_id}.jpg") as im:
                    batch.append(prep(im.convert("RGB")))
            out.append(model(torch.stack(batch)).numpy())
            print(f"  {min(start + BATCH, len(image_ids))} / {len(image_ids)}")
    return np.vstack(out)


def images_fingerprint(image_ids) -> str:
    """SHA-256 du contenu de toutes les images utilisées (dans l'ordre des image_id)."""
    h = hashlib.sha256()
    for image_id in image_ids:
        h.update(image_id.encode())
        with open(IMAGES / f"{image_id}.jpg", "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def project_pca(x: np.ndarray):
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    xc = x - x.mean(axis=0)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    coords = xc @ vt[:2].T
    explained = (s[:2] ** 2).sum() / (s ** 2).sum()
    return coords, f"PCA, variance expliquée par les 2 axes : {explained:.1%}"


def project_umap(x: np.ndarray):
    import umap
    coords = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                       metric="cosine", random_state=SEED).fit_transform(x)
    return coords, "UMAP (n_neighbors=15, min_dist=0.1, cosine, random_state=42)"


def project_tsne(x: np.ndarray):
    from sklearn.manifold import TSNE
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    coords = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(xn)
    return coords, "t-SNE (perplexity=30, init=pca, random_state=42)"


def knn_purity_full(vectors: np.ndarray, mask: np.ndarray, k: int = K_NEIGHBORS) -> float:
    """Même mesure, mais dans l'espace d'origine à 512 valeurs (distance cosinus)."""
    xn = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    sim = xn @ xn.T
    np.fill_diagonal(sim, -np.inf)
    nn = np.argsort(-sim, axis=1)[:, :k]
    return float(mask[nn[mask]].mean())


def knn_purity(coords: np.ndarray, mask: np.ndarray, k: int = K_NEIGHBORS) -> float:
    """Pour chaque image du groupe : part de ses k plus proches voisins (en 2D) qui sont du groupe."""
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, :k]
    return float(mask[nn[mask]].mean())


def replace_log_section(log_path: Path, title: str, body: str) -> None:
    text = log_path.read_text(encoding="utf-8") if log_path.exists() else "# Journal de décisions (données)\n"
    text = re.sub(rf"\n## {re.escape(title)}.*?(?=\n## |\Z)", "", text, flags=re.S)
    log_path.write_text(text.rstrip("\n") + f"\n\n## {title} ({datetime.now():%Y-%m-%d %H:%M})\n" + body,
                        encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsne", action="store_true", help="Projection t-SNE (déjà la valeur par défaut).")
    ap.add_argument("--pca", action="store_true", help="Projection PCA au lieu de t-SNE.")
    ap.add_argument("--umap", action="store_true", help="Projection UMAP au lieu de t-SNE.")
    ap.add_argument("--recompute", action="store_true", help="Ignorer le cache des vecteurs.")
    args = ap.parse_args()

    feat = pd.read_csv(DATA / "features_no_embedding.csv")
    truth = pd.read_csv(DATA / "ground_truth.csv")
    ids = feat["image_id"].tolist()

    fingerprint = images_fingerprint(ids)
    use_cache = False
    if CACHE.exists() and not args.recompute and np.load(CACHE).shape[0] == len(ids):
        if CACHE_META.exists():
            saved = json.loads(CACHE_META.read_text(encoding="utf-8"))
            use_cache = saved.get("images_sha256") == fingerprint
            if not use_cache:
                print("Les images ont changé depuis le calcul du cache : recalcul.")
        else:
            print("Cache ancien sans empreinte : accepté, empreinte enregistrée maintenant "
                  "(utilise --recompute si tu as modifié les images depuis).")
            CACHE_META.write_text(json.dumps({"images_sha256": fingerprint}), encoding="utf-8")
            use_cache = True
    if use_cache:
        print(f"Vecteurs lus depuis le cache : {CACHE}")
        vectors = np.load(CACHE)
    else:
        print(f"Extraction ResNet-18 sur {len(ids)} images (quelques minutes sur CPU)...")
        vectors = extract_vectors(ids)
        np.save(CACHE, vectors)
        CACHE_META.write_text(json.dumps({"images_sha256": fingerprint}), encoding="utf-8")

    if args.umap:
        coords, method = project_umap(vectors)
        name = "UMAP"
    elif args.pca:
        coords, method = project_pca(vectors)
        name = "PCA"
    else:
        coords, method = project_tsne(vectors)
        name = "t-SNE"
    METHOD_FILE.write_text(json.dumps({"name": name, "description": method, "seed": SEED},
                                      ensure_ascii=False), encoding="utf-8")

    feat["emb_x"] = coords[:, 0].round(3)
    feat["emb_y"] = coords[:, 1].round(3)
    feat.to_csv(DATA / "features.csv", index=False)

    # ---------------- Contrôles
    s3_ids = set(truth.loc[truth["scenario_id"] == "S3", "image_id"])
    is_s3 = feat["image_id"].isin(s3_ids).to_numpy()
    purity_s3 = knn_purity(coords, is_s3)
    purity_s3_512 = knn_purity_full(vectors, is_s3)
    base_s3 = float(is_s3.mean())

    purities = []
    for label in sorted(feat["label"].unique()):
        m = (feat["label"] == label).to_numpy()
        purities.append(knn_purity(coords, m))
    class_purity = float(np.mean(purities))

    ok_s3 = purity_s3 >= MIN_ISLAND_PURITY
    print("\n" + "=" * 60)
    print("BILAN ÉTAPE 7")
    print("=" * 60)
    print(f"Projection : {method}")
    print(f"Table finale : {len(feat)} lignes, {feat.shape[1]} colonnes -> {DATA / 'features.csv'}")
    print(f"Valeurs manquantes : {int(feat.isna().sum().sum())}")
    print(f"\n[{'OK' if ok_s3 else 'ATTENTION'}] S3 : pureté des {K_NEIGHBORS} voisins = {purity_s3:.2f} "
          f"(hasard = {base_s3:.2f}, attendu >= {MIN_ISLAND_PURITY})")
    print(f"[diagnostic] S3 dans l'espace à 512 valeurs : pureté = {purity_s3_512:.2f} (hasard = {base_s3:.2f})")
    print(f"[info] Pureté moyenne par classe = {class_purity:.2f} (hasard = 0.10)")
    if not ok_s3:
        print("  -> Îlot peu net. Essaie --umap (pip install umap-learn).")

    replace_log_section(
        DATA / "decisions_log.md", "Étape 7 : embedding 2D",
        "- Vecteurs : ResNet-18 pré-entraîné ImageNet (gelé), 512 valeurs avant la couche de classification. "
        "Prétraitement : redimensionnement 256, recadrage central 224.\n"
        f"- Projection : {method}.\n"
        f"- S3 : pureté des {K_NEIGHBORS} plus proches voisins en 2D = {purity_s3:.2f} "
        f"(hasard {base_s3:.2f}) -> {'OK' if ok_s3 else 'ATTENTION'}.\n"
        f"- S3 dans l'espace d'origine (512 valeurs, cosinus) : pureté = {purity_s3_512:.2f}.\n"
        f"- Pureté moyenne par classe = {class_purity:.2f} (hasard 0.10).\n"
        "- Limite : le recadrage central peut couper des objets ; les images S3 (160 px) sont agrandies "
        "à 224 px avant le calcul.\n",
    )


if __name__ == "__main__":
    main()
