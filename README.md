# Un outlier dans un graphique agrégé : retrouver les images responsables

Projet de visualisation de données (équipe de quatre). Ce dépôt contient le jeu de données, la logique de traçage, l'évaluation et les tests. L'interface finale est développée à part.

## 1. Objectif

Un graphique agrégé (moyenne de luminosité par jour, flou par caméra) montre un outlier, mais il a perdu l'identité des images. La question du projet : **comment retrouver, dans un autre graphique, les images qui ont causé cet outlier ?**

Idée centrale : chaque marque du graphique doit se souvenir des images qui l'ont produite. Trois motifs de traçage :

- **Appartenance** : cliquer une marque (un jour, une caméra) et lister ses images.
- **Contribution** : classer les images selon leur part dans l'écart observé.
- **Inter-vues** : reporter la sélection dans les autres graphiques et dire ce que les images partagent (caméra, classe).

Pour mesurer si l'outil fonctionne, nous **plantons** des anomalies connues dans le jeu de données (vérité terrain) :

| Scénario | Ce qui est planté | Vue attendue | Verdict attendu de l'outil |
|---|---|---|---|
| S1 | un jour (2026-10-18) : 30 images sur 100 assombries | C1 : luminosité moyenne par jour | `cause_found` |
| S3 | la caméra B : images réduites, floues, très compressées (450 images) | C3 : flou par caméra | caméra B seule signalée |
| CTRL | un autre jour (2026-10-07) : toutes les images légèrement éclaircies | C1 | `no_single_cause` (l'outil ne doit pas inventer de cause) |

## 2. Structure du dépôt

```
data_ves_project/
├─ scripts/
│  ├─ 01_sample_imagenette.py     échantillonnage des images
│  ├─ 02_simulate_and_inject.py   métadonnées simulées + anomalies plantées
│  ├─ 03_extract_features.py      luminosité, contraste, flou (valeurs mesurées)
│  ├─ 04_embedding.py             vecteurs ResNet-18 + projection 2D (t-SNE)
│  ├─ 05_plot_embedding.py        contrôle visuel de l'embedding
│  ├─ 06_freeze_dataset.py        validation, gel du jeu v1, documentation
│  ├─ 07_evaluate.py              évaluation du traçage contre la vérité terrain
│  ├─ 08_figures.py               figures statiques pour le rapport
│  ├─ tracing.py                  logique de traçage (contrat de l'équipe)
│  └─ make_mock_data.py           jeu factice, même schéma (développement en parallèle)
├─ tests/test_dataset_tracing.py  37 tests automatiques
├─ data/                          jeu de données v1 (voir data/README.md)
├─ requirements.txt
├─ .gitignore
└─ README.md                      ce fichier
```

`data/README.md` décrit le jeu de données lui-même (généré par `06_freeze_dataset.py`). Ce fichier-ci décrit le projet.

## 3. Installation (Windows, PowerShell)

Testé avec Python 3.12.4. Toutes les commandes se lancent **depuis la racine du projet** (le dossier qui contient `scripts/` et `data/`).

### 3.1 Créer et activer l'environnement virtuel

```powershell
cd C:\chemin\vers\data_ves_project
python -m venv .venv
.venv\Scripts\activate
```

Le préfixe `(.venv)` doit apparaître au début de la ligne. Si PowerShell refuse l'activation :

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.venv\Scripts\activate
```

Pourquoi un environnement dédié : l'installation Anaconda globale contient des bibliothèques compilées pour NumPy 1.x, ce qui produit de longs messages rouges avec NumPy 2.x (voir le dépannage).

### 3.2 Installer les dépendances

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`torch` et `torchvision` sont lourds (environ 200 Mo). Si leur installation échoue, installe la version CPU à part :

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Rôle de chaque dépendance :

| Paquet | Utilisé par | Version vue pendant le projet |
|---|---|---|
| numpy, pandas, pillow | tous les scripts | numpy 2.5.5, pillow 13.0.0 |
| torch, torchvision | `04_embedding.py` (ResNet-18 pré-entraîné) | |
| scikit-learn | `04_embedding.py` (t-SNE) | 1.9.1 |
| matplotlib | `05_plot_embedding.py`, `08_figures.py` | 3.11.2 |
| pytest | `tests/` | 9.2.0 |

`requirements.txt` donne les versions **minimales**. Pour figer exactement votre environnement : `pip freeze > requirements-lock.txt`.

### 3.3 Vérifier l'installation

```powershell
python --version
python -c "import numpy, pandas, PIL, sklearn, matplotlib; print('ok')"
```

## 4. Reproduire le jeu de données (étapes 1 à 8)

Graine aléatoire 42 partout : deux exécutions donnent les mêmes fichiers. Les valeurs de la colonne « Résultat attendu » sont celles obtenues lors de notre exécution.

| Étape | Commande | Ce qu'elle fait | Résultat attendu |
|---|---|---|---|
| 1 | `python scripts\01_sample_imagenette.py` | Télécharge Imagenette (320 px, environ 326 Mo), tire 300 images par classe | 3 000 images ; 2 953 RGB et 47 en niveaux de gris |
| 2 | `python scripts\02_simulate_and_inject.py` | Simule `upload_date` et `source_camera` (30 jours, 4 caméras), plante S1, S3 et CTRL sur des copies | S1 : 30 images ; S3 : 450 ; CTRL : 100 ; jours naturels \|z\| max = 2,13 |
| 3 | `python scripts\03_extract_features.py` | Mesure luminosité, contraste, flou après injection | `TOUT EST OK` ; S1 z = -4,23 ; CTRL z = +3,57 ; autres jours \|z\| max 1,89 ; S3 AUC du flou 0,994 |
| 4 | `python scripts\04_embedding.py` | ResNet-18 (512 valeurs par image), puis projection t-SNE en 2D | pureté S3 : 0,82 en t-SNE, 0,73 en 512 valeurs ; pureté par classe 0,94 |
| 5 | `python scripts\05_plot_embedding.py` | Écrit `data/embedding_check.png` (à regarder avant de parler d'îlot) | sous-groupes en bordure des classes, pas d'îlot unique |
| 6 | `python scripts\06_freeze_dataset.py` | Valide et gèle le jeu v1 (MANIFEST SHA-256, data dictionary, README) | `Jeu gelé : v1` |

Remarques :

- Le téléchargement de l'étape 1 est lourd. S'il échoue, place l'archive `imagenette2-320.tgz` dans `data/raw/` à la main et relance.
- L'étape 4 met les vecteurs en cache (`data/embeddings_512.npy`) : seul le premier lancement exécute ResNet (quelques minutes sur CPU).
- `04_embedding.py` utilise t-SNE par défaut. `--pca` ou `--umap` donnent d'autres projections mais **remplacent** `data/features.csv` : relance ensuite `06_freeze_dataset.py` et les tests.
- Le tirage des jours de l'étape 2 est refait tant qu'un jour naturel dépasse \|z\| = 2,5, pour qu'aucun outlier non planifié n'apparaisse dans C1.

Fichiers produits dans `data/` : `features.csv` (une ligne par image, 12 colonnes), `ground_truth.csv` (images plantées, **réservé à l'évaluation**), `images/` (images de travail), `originals/` (images d'origine, jamais modifiées), `MANIFEST.json`, `data_dictionary.csv`, `README.md`, `decisions_log.md`.

## 5. Utiliser le traçage

`scripts/tracing.py` est le contrat avec le reste de l'équipe. Il ne lit jamais `ground_truth.csv` (un test le vérifie).

```python
import pandas as pd
import tracing as T          # lancer depuis scripts/ ou ajouter scripts/ au chemin

feat = T.prepare(pd.read_csv('data/features.csv'))
series = T.daily_series(feat)                      # luminosité moyenne par jour (C1)
flags = T.flag_outliers(series)                    # IQR ; method='rz' pour le z-score robuste
flagged = set(flags.index[flags['flagged']])

res = T.trace_day(feat, '2026-10-18', flagged_days=flagged)
res['verdict']    # 'cause_found' ou 'no_single_cause'
res['ranked']     # DataFrame [image_id, score], la plus responsable en premier
res['selected']   # image_id retenues (vide si pas de cause unique)
res['reason']     # phrase prête à afficher
res['summary']    # phrases inter-vues (ce que partagent les images retenues)

res_cam = T.trace_group(feat, 'source_camera', 'B')
```

Méthode pour une journée : chaque image est standardisée par rapport aux images de la même caméra sur les jours non signalés (luminosité, contraste, log du flou) ; son score est sa projection sur la direction du décalage du jour ; un test de permutation (1 000 tirages) décide s'il existe un petit sous-ensemble qui explique l'écart (`cause_found`) ou si le décalage est diffus (`no_single_cause`).

## 6. Évaluation

```powershell
python scripts\07_evaluate.py
```

Écrit `data/evaluation_results.csv`. Résultats mesurés :

| Mesure | Résultat |
|---|---|
| C1 : jours signalés (IQR et z-score robuste) | exactement 2026-10-07 et 2026-10-18, 0 faux, 0 manqué |
| S1 : verdict | `cause_found`, p = 0,021 (confiance moyenne), 37 images retenues |
| S1 : precision@10 / @20 / @30 | 1,00 / 0,95 / 0,97 |
| S1 : classement naïf (les plus sombres d'abord) | 0,80 / 0,85 / 0,83 |
| S1 : hasard | 0,30 |
| S1 : groupe retenu | précision 0,81 ; rappel 1,00 |
| CTRL : verdict | `no_single_cause`, p = 0,36 |
| Fausses alertes (28 jours normaux) | 1 à p < 0,05 (2026-10-09) ; 0 à p < 0,01 |
| S3 : caméra signalée | B seule (effet +0,99) ; aucune classe signalée |

Lecture honnête : l'avantage sur le classement naïf est réel mais modéré (0,95 contre 0,85 à k = 20) ; la valeur ajoutée principale est que l'outil rend un **verdict** (cause ou pas de cause). Le groupe retenu pour S1 est une liste de candidats (37 images pour 30 plantées). Pour S3, la précision et le rappel de l'appartenance valent 1,00 par construction (S3 est défini comme la caméra B) : le vrai test est que B soit la seule caméra signalée.

## 7. Tests

```powershell
python -m pytest tests -v
```

37 tests, attendus tous réussis (environ 3 à 10 secondes) :

- le jeu v1 n'a pas changé depuis le gel (empreintes SHA-256 du MANIFEST) et respecte son schéma ;
- la vérité terrain est cohérente (S3 = caméra B exactement, effectifs 30 / 450 / 100) ;
- le traçage donne les résultats attendus (exemple d'IQR du cours, verdicts S1, CTRL et S3, stabilité du verdict avec 4 graines, reproductibilité) ;
- `tracing.py` ne lit pas la vérité terrain.

Les seuils des tests viennent des résultats mesurés ci-dessus : ils protègent contre une régression, ils ne prouvent pas à eux seuls que la méthode est juste. Si un test échoue, cherche ce qui a changé dans les données ou le code avant de modifier un seuil.

**Après tout changement de `data/features.csv`** (par exemple une autre projection en étape 4) : relance `06_freeze_dataset.py` pour régénérer le MANIFEST, puis les tests.

## 8. Figures statiques

```powershell
python scripts\08_figures.py
```

Écrit dans `data/figures/` : `s1_avant_apres.png` (images et histogrammes avant/après, même échelle), `flou_ecdf_par_camera.png` (répartition cumulée du flou par caméra), `correlation_spearman.png` (corrélations entre les trois mesures, calculées sur les 3 000 images, y compris les images plantées).


## 9. Dépannage

| Symptôme | Cause et solution |
|---|---|
| Longs messages rouges « A module that was compiled using NumPy 1.x… » | Tu lances le Python d'Anaconda, pas celui du `.venv`. Active l'environnement (`.venv\Scripts\activate`). Si les figures ou les tests s'exécutent malgré tout, ce sont des avertissements, pas des erreurs. |
| `Le terme '01_sample_imagenette.py' n'est pas reconnu` | Il manque `python` devant le nom du fichier. |
| `FileNotFoundError: data/...` | Tu n'es pas à la racine du projet. Les scripts utilisent des chemins relatifs. |
| Le téléchargement s'arrête | Relance la même commande, ou dépose l'archive à la main dans `data/raw/`. |
| `test_dataset_unchanged_since_freeze` échoue | `data/features.csv` ou `ground_truth.csv` a changé depuis le gel (par exemple après `04_embedding.py --pca`). Si le changement est voulu, relance `06_freeze_dataset.py`. Sinon, restaure la copie. |
| `ÉCHEC : data/embedding_method.json absent` | Lance `04_embedding.py` avant `06_freeze_dataset.py`. |
| `[ATTENTION]` sur la pureté de S3 à l'étape 4 | Attendu : la pureté 0,82 est inférieure au seuil 0,90, qui était une estimation sans base. Ce n'est pas une erreur (voir les limites). |

## 10. Limites

- `upload_date` et `source_camera` sont **synthétiques** (tirés au hasard, indépendants du contenu) ; les anomalies sont plantées, pas observées.
- Trois mesures (luminosité, contraste, flou) servent au classement. Elles correspondent à ce que S1 modifie ; une vraie cause modifierait souvent d'autres propriétés.
- Les images modifiées sont ré-encodées en JPEG : format et taille de fichier ne doivent pas servir de variable de détection.
- L'embedding (ResNet-18 + t-SNE) range surtout les images par contenu. S3 y forme des sous-groupes en bordure des classes, pas un îlot unique ; les distances t-SNE ne sont pas interprétables. C'est pourquoi S3 est attendu en C3 (flou par caméra) et l'embedding sert au cross-view.
- 3 000 images, une seule graine, un seul jeu de données : les résultats ne sont pas testés sur d'autres tirages.
- Le verdict S1 est de confiance moyenne (p = 0,021) ; 1 fausse alerte sur 28 jours normaux à p < 0,05.

## 11. Lien avec le cours

| Chapitre | Où dans le projet |
|---|---|
| 1 : type de donnée et type de graphique ; précision, rappel, AUC ; Anscombe | courbe (temps), boîte (flou par groupe), nuage (embedding) ; AUC du flou = 0,994 ; le contrôle visuel de l'embedding a infirmé notre hypothèse d'îlot |
| 2 : IQR et clôtures à 1,5 × IQR ; boîtes, ECDF ; corrélation et variable cachée | détection des jours aberrants ; `08_figures.py` ; la caméra est la cause de S3, pas la classe |
| 3 : liaison entre vues, état partagé, tableaux de bord | cross-view dans l'interface finale |
| 4 : message, couleur, annotations | gris pour le contexte et une seule couleur d'accent (orange) ; titres qui énoncent le message |

## 12. Sources et licence


- Images : Imagenette, Jeremy Howard (fast.ai), dépôt sous licence Apache 2.0 ; les images proviennent d'ImageNet. Usage académique uniquement.
