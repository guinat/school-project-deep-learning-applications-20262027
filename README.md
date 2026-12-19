# Usine 4.0

CY Tech, ING3 IA

Faikidine Ahmed, Elyes Dos Santos, Nathan Guihot, Arno Guillarme et Clément Otero.

Le projet porte sur la détection des défauts de surface des tôles, la reconnaissance des craquelures avec 15 exemples et la surveillance des pompes. Le [rapport](projet/rapport.pdf) présente les résultats et nos recommandations.

## Installation

Depuis la racine du dépôt, avec [uv](https://docs.astral.sh/uv/) installé, lancer `uv sync --frozen` (Python 3.13).

Télécharger [NEU-DET sur Kaggle](https://www.kaggle.com/datasets/zy12345/neudet) et décompresser l'archive dans `donnees/NEU/` en conservant son arborescence. On doit retrouver `NEU-DET/IMAGES/` et `NEU-DET/ANNOTATIONS/` dans ce dossier. Le premier lancement nécessite Internet pour SKAB et les poids ImageNet d'EfficientNet.

## Exécution

À la racine du dépôt, lancer une seule commande.

```bash
uv run --frozen python -m projet.main
```

Durée mesurée sur un clone propre avec un Intel Core Ultra 7 255HX sous Linux sur CPU : 56 secondes, après installation et extraction de NEU-DET.

## Résultats

- `sorties/classification.json` contient les résultats par classe, les matrices de confusion et les essais avec 15 craquelures.
- `sorties/detection.json` compare le contraste local et YOLO, puis vérifie aussi le type de chaque défaut localisé.
- `sorties/pumps.json` donne les seuils, délais et fausses alertes par essai sur SKAB.

Les classifieurs sont réentraînés à chaque lancement. Pour refaire un entraînement long, déplacer le fichier correspondant hors de `projet/poids/` avant de relancer la commande. YOLO utilise `brique2_yolov8n_320.pt` et l'autoencodeur utilise `pump_train_0_3.pt`. Réentraîner YOLO peut dépasser 15 minutes.

Les fichiers `brique*.py` conservent les essais exploratoires. Le rapport reprend les mesures du pipeline final, avec 180 images par classe avant réduction et une normalisation SKAB apprise seulement sur les essais 0 à 3.

**Usage de l'IA**

Aide au développement du pipeline, aux essais sur les défauts rares, aux vérifications et à la rédaction du rapport et du README.
