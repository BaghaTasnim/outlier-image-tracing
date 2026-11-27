"""
05_plot_embedding.py : contrôle visuel de l'embedding (à regarder AVANT de parler d'« îlot »).

Entrées : data/features.csv, data/ground_truth.csv
Sortie  : data/embedding_check.png   (gauche : S3 vs reste ; droite : classes)

Installation : pip install matplotlib
Utilisation  : python 05_plot_embedding.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATA = Path("data")
feat = pd.read_csv(DATA / "features.csv")
truth = pd.read_csv(DATA / "ground_truth.csv")
is_s3 = feat["image_id"].isin(truth.loc[truth["scenario_id"] == "S3", "image_id"])

fig, ax = plt.subplots(1, 2, figsize=(14, 6.5))

ax[0].scatter(feat.loc[~is_s3, "emb_x"], feat.loc[~is_s3, "emb_y"], s=6, c="#b0b0b0", label="autres caméras")
ax[0].scatter(feat.loc[is_s3, "emb_x"], feat.loc[is_s3, "emb_y"], s=6, c="#d62728", label="caméra B (S3)")
ax[0].set_title("S3 : caméra B contre le reste")
ax[0].legend(markerscale=3)

for label, g in feat.groupby("label"):
    ax[1].scatter(g["emb_x"], g["emb_y"], s=6, label=label)
ax[1].set_title("Mêmes points, colorés par classe")
ax[1].legend(markerscale=3, fontsize=7, ncol=2)

for a in ax:
    a.set_xlabel("emb_x")
    a.set_ylabel("emb_y")
fig.tight_layout()
fig.savefig(DATA / "embedding_check.png", dpi=130)
print("Image écrite :", DATA / "embedding_check.png")
