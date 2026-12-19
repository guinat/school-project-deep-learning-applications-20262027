import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="Usine 4.0 · Brique 4 · Défauts rares",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import json
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    root = (mo.notebook_dir() or Path.cwd() / "projet").parent
    sys.path.insert(0, str(root))
    return json, mo, np, plt, root


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Brique 4 · Défauts rares

    ## 1. Quinze photos de craquelures suffisent-elles ?

    Les craquelures forment un réseau de fines fissures. Nous cherchons à reconnaître
    ce type de défaut sur une photo déjà signalée par un opérateur. La localisation
    des fissures reste une tâche distincte, étudiée dans la brique 2.

    Sur NEU-DET, nous passons de 180 à **15 photos de craquelures** tirées sans remise
    (graine 0). Les cinq autres classes gardent 180 photos chacune. L'entraînement
    passe ainsi de 1 080 à 915 photos. Pour chaque classe, les mêmes 20 photos servent
    à la validation et les mêmes 100 photos au test dans les huit expériences.
    """)


@app.cell
def _(json, root):
    # Reuse the final evaluation when available. Run only classification on a fresh clone.
    output = root / "sorties" / "classification.json"
    if output.exists():
        experiment = json.loads(output.read_text(encoding="utf-8"))
    else:
        import torch
        from threadpoolctl import threadpool_limits

        from projet import classification

        torch.set_num_threads(min(4, torch.get_num_threads()))
        with threadpool_limits(limits=1, user_api="blas"):
            experiment = classification.run()
    results = experiment["results"]
    return experiment, results


@app.cell(hide_code=True)
def _(experiment, mo):
    mo.accordion({"Les 15 photos retenues": ", ".join(experiment["rare_images"])})


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Méthodes et réglages

    Le **SVM** utilise les contours (HOG) et la texture (LBP). Pour **EfficientNet-B0**,
    nous gardons les premières couches préentraînées sur ImageNet et apprenons une
    régression logistique. Les deux méthodes utilisent les mêmes 15 photos.

    Nous testons deux corrections séparément. La pondération donne plus de poids aux
    exemples rares. Les retournements horizontal, vertical et la rotation de 180°
    ajoutent 45 vues des 15 photos. Aucune image de validation ou de test n'est augmentée.

    Une craquelure manquée coûte dix unités de reprise, toute autre confusion une unité.
    Sur la validation, nous cherchons le couple qui minimise ce coût en faisant varier
    la régularisation (C) et le bonus ajouté au score des craquelures. À coût égal,
    nous préférons le plus petit bonus puis le plus petit C.
    """)


@app.cell
def _(mo, results):
    methods = {"svm": "SVM", "efficientnet": "EfficientNet"}
    scenarios = {"full": "180 photos", "rare": "15 photos",
                 "balanced": "15 + pondération", "flips": "15 + retournements"}
    rows = []
    for _method, _name in methods.items():
        for _scenario, _label in scenarios.items():
            _run = results[f"{_method}_{_scenario}"]
            _rare = _run["metrics"]["crazing"]
            rows.append({
                "Modèle": _name, "Entraînement": _label,
                "C": _run["C"], "Bonus": _run["offset"], "Coût validation": _run["validation_cost"],
                "Rappel (%)": round(100 * _rare["recall"], 1),
                "Précision (%)": round(100 * _rare["precision"], 1),
                "F1 (%)": round(100 * _rare["f1-score"], 1), "Coût test": _run["cost"],
            })
    mo.vstack([
        mo.md("## 3. Résultats\n\nLes trois pourcentages concernent uniquement les craquelures du test. Les coûts portent sur les six classes."),
        mo.ui.table(rows, selection=None, pagination=False),
    ])
    return methods, scenarios


@app.cell
def _(methods, mo, np, plt, results, scenarios):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    _y = np.arange(len(scenarios))
    for _i, (_method, _name) in enumerate(methods.items()):
        _runs = [results[f"{_method}_{key}"] for key in scenarios]
        _scores = [100 * run["metrics"]["crazing"]["f1-score"] for run in _runs]
        _costs = [run["cost"] for run in _runs]
        for _axis, _values in zip(_axes, (_scores, _costs)):
            _bars = _axis.barh(_y + (_i - 0.5) * 0.37, _values, height=0.35,
                               color=("#44658b", "#16816c")[_i], label=_name)
            _axis.bar_label(_bars, fmt="%.1f" if _axis is _axes[0] else "%d", padding=3)
    for _axis, _title in zip(_axes, ("F1 des craquelures (%)", "Coût total sur le test")):
        _axis.set_title(_title)
        _axis.set_yticks(_y, list(scenarios.values()))
        _axis.invert_yaxis()
        _axis.margins(x=0.25)
        _axis.spines[["top", "right"]].set_visible(False)
    _axes[1].tick_params(labelleft=False)
    _axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.07), ncol=2, frameon=False)
    mo.as_html(_fig)


@app.cell(hide_code=True)
def _(mo, results):
    _svm = results["svm_rare"]
    _balanced = results["svm_balanced"]
    _false = sum(row[0] for row in _svm["confusion"][1:])
    _remaining = sum(row[0] for row in _balanced["confusion"][1:])
    _f1 = [100 * results[f"svm_{key}"]["metrics"]["crazing"]["f1-score"]
           for key in ("full", "rare", "balanced")]
    mo.md(f"""
    ## 4. Pourquoi le rappel seul ne suffit pas

    Avec 15 photos, le SVM retrouve les 100 craquelures, mais classe aussi **{_false} autres
    photos** comme des craquelures. Son F1 perd {_f1[0] - _f1[1]:.1f} points.
    La pondération en récupère {_f1[2] - _f1[1]:.1f} et ramène les fausses alertes à {_remaining}.
    Les retournements font manquer huit craquelures. Le coût augmente malgré un meilleur F1
    que celui du SVM avec 15 photos seules.

    ## 5. Fiche de décision

    | Question | Conclusion |
    |---|---|
    | Quel modèle retenir ? | EfficientNet avec 15 photos sans correction. Les trois variantes à 15 photos ont le même coût de validation, une unité. |
    | Quelle perte sur le test ? | Aucune perte observée sur les craquelures. L'unique erreur sur 600 photos est une rayure classée comme inclusion. |
    | Que vaut la référence classique ? | La pondération donne le coût de validation le plus bas du SVM à 15 photos. Son coût sur le test est de {_balanced["cost"]} unités. |
    | Peut-on automatiser le contrôle ? | Garder la validation humaine. Il faut refaire l'essai avec d'autres tirages et des photos de la ligne, y compris des tôles saines. |
    """)


if __name__ == "__main__":
    app.run()
