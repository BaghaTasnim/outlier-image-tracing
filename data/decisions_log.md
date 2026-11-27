# Journal de décisions (données)

## Étape 3 : échantillonnage (2026-11-26 21:56)
- Source : Imagenette 320 px, partition `train` uniquement.
- Échantillon stratifié : 300 images par classe, 3000 au total.
- Graine aléatoire : 42. Mélange global avant attribution des `image_id`.
- Images originales conservées intactes dans `data/originals/`.
- Modes d'image : {'RGB': 2953, 'L': 47}

## Étapes 4-5 : métadonnées simulées et anomalies (2026-11-26 22:11)
- Jours (30) et caméras ['A', 'B', 'C', 'D'] répartis de façon équilibrée puis permutés au hasard (graine 42) : indépendants du contenu. Métadonnées SYNTHÉTIQUES.
- Tirage n° 4 retenu : on rejette les tirages où un jour naturel a déjà |z robuste| > 2.5 (|z| naturel max retenu : 2.13), pour éviter un outlier non planifié.
- S1 : 2026-10-18, 30 images sur 100 assombries (pixels x 0.4). Part calibrée automatiquement : 30%. z prévu = -4.43 (cible <= -4.0).
- S3 : caméra B (450 images) : petit côté 160 px, flou gaussien 2.0, JPEG qualité 70.
- CTRL : 2026-10-07, toutes les images (100) éclaircies de +18. z prévu = 3.59 (cible >= 3.5). Aucune image n'est la cause.
- Les images modifiées sont ré-encodées en JPEG : ne pas utiliser le format ou la taille de fichier comme variable de détection.

## Étape 6 : variables mesurées (2026-11-26 22:17)
- brightness / contrast / blur_score mesurés sur les images de travail, en niveaux de gris.
- blur_score = variance du laplacien 4-voisins.
- S1   2026-10-18 : z mesuré = -4.23  (attendu <= -3.5) -> OK
- CTRL 2026-10-07 : z mesuré = +3.57  (attendu >= 3.0) -> OK
- Autres jours : |z| max = 1.89  (attendu <= 2.5) -> OK
- S3   caméra B : AUC du flou = 0.994  (attendu >= 0.95) ; médiane blur_score 19.4 contre 1144.7 -> OK

## Étape 7 : embedding 2D (2026-11-27 10:46)
- Vecteurs : ResNet-18 pré-entraîné ImageNet (gelé), 512 valeurs avant la couche de classification. Prétraitement : redimensionnement 256, recadrage central 224.
- Projection : t-SNE (perplexity=30, init=pca, random_state=42).
- S3 : pureté des 10 plus proches voisins en 2D = 0.82 (hasard 0.15) -> ATTENTION.
- S3 dans l'espace d'origine (512 valeurs, cosinus) : pureté = 0.73.
- Pureté moyenne par classe = 0.94 (hasard 0.10).
- Limite : le recadrage central peut couper des objets ; les images S3 (160 px) sont agrandies à 224 px avant le calcul.

## Étape 8 : gel du jeu v1 (2026-11-27 10:46)
- Vérifications passées : colonnes, unicité de image_id, valeurs manquantes, images présentes, cohérence de la vérité terrain (S3 = caméra B).
- Décision : `expected_view` de S3 passe de C2 à C3. Raison : le contrôle visuel de l'embedding (t-SNE) montre des sous-groupes en bordure des classes, pas un îlot unique ; le flou par caméra (AUC 0.994, calculée sur les données) est la vue la plus fiable. L'embedding sert au cross-view. Ancienne version : ground_truth_v0.csv.
- Jeu v1 gelé : empreintes dans MANIFEST.json.
