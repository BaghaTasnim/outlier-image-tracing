# Jeu de données du projet (version v1)

Projet : « Un outlier dans un graphique agrégé : comment retrouver les images responsables ? »

## Contenu
- 3000 images Imagenette (320 px), 10 classes, 300 images par classe, partition `train`, graine 42.
- `features.csv` : une ligne par image, clé `image_id` (voir `data_dictionary.csv`).
- `ground_truth.csv` : une ligne par image plantée (`scenario_id`, `role`, `expected_view`). **À ne jamais utiliser comme variable de l'outil** : réservé à l'évaluation.
- `images/` : images de travail (après injection). `originals/` : images d'origine, jamais modifiées.
- `MANIFEST.json` : empreintes SHA-256 et effectifs, pour vérifier que le jeu n'a pas changé.

## Anomalies plantées
| Scénario | Ce qui est planté | Images | Rôle | Vue attendue |
|---|---|---|---|---|
| S1 | 2026-10-18 : une part des images du jour est assombrie | 30 | culprit | C1 (série temporelle) |
| S3 | caméra B : images réduites, floues et très compressées | 450 | culprit | C3 (blur par caméra) ; C2 en cross-view |
| CTRL | 2026-10-07 : toutes les images du jour légèrement éclaircies, aucune n'est « la cause » | 100 | diffuse | C1 (l'outil doit répondre « pas de cause unique ») |

13 image(s) appartiennent à deux scénarios.

## Reproduire
```
python 01_sample_imagenette.py
python 02_simulate_and_inject.py
python 03_extract_features.py
python 04_embedding.py --tsne
python 06_freeze_dataset.py
```
Graine 42 partout. Les empreintes de `MANIFEST.json` permettent de comparer deux exécutions.

## Limites à connaître
- `upload_date` et `source_camera` sont **synthétiques** (tirés au hasard) ; les anomalies sont plantées, pas observées.
- Les images modifiées sont ré-encodées en JPEG : ne pas utiliser le format ou la taille de fichier comme variable.
- L'embedding (ResNet-18 + t-SNE) range les images surtout par contenu : S3 y forme des sous-groupes en bordure des classes, pas un îlot unique. Les distances t-SNE ne sont pas interprétables.
- 3 000 images, une seule graine : les résultats ne sont pas testés sur d'autres tirages.

## Source et licence
Imagenette, Jeremy Howard (fast.ai), dépôt sous licence Apache 2.0 ; les images proviennent d'ImageNet. Usage académique uniquement.
