# TDs de Faïkidine AHMED

TDs du module « Application au deep learning » (ING3 IA, CY Tech).

## Où se trouve quoi

- **Source** : https://github.com/faikidine/ing3-Appl-DeepLearning-tps.
- **Copie "miroir" dans le groupe** : le dossier `faikidine_ahmed/` du dépôt du groupe (https://github.com/guinat/school-project-deep-learning-applications-20262027). Il est récupéré depuis la source avec `git subtree`, sans `--squash`, donc avec l'historique.

Le dossier `faikidine_ahmed/` ne doit jamais être modifié à la main. Chaque changement est fait dans la source, puis récupéré dans le groupe :

```bash
git subtree pull --prefix=faikidine_ahmed tps main
```

## Lancer un TD

Les TD utilisent `outils/tp_utils.py` et l'environnement Python du dépôt du groupe :

```bash
cd ing3-Appl-DeepLearning-tps
source ../school-project-deep-learning-applications-20262027/.venv/bin/activate
export PYTHONPATH=../school-project-deep-learning-applications-20262027/outils
marimo edit tp3_series_temporelles.py
```

Depuis `faikidine_ahmed/` dans le dépôt du groupe, l'export n'est pas nécessaire : les notebooks trouvent `outils/` dans le dossier parent.
