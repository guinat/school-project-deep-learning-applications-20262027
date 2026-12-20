import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="Usine 4.0 - Brique 2 : Localisation des défauts",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import shutil
    import sys
    from pathlib import Path

    import cv2
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    return cv2, mo, np, pd, plt, shutil, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet Usine 4.0 — Brique 2 : Localisation des défauts

    **Membres :** Elyes DOS SANTOS, Nathan GUIHOT, Faikidine AHMED, Arno GUILLARME, Clement OTERO

    ## 1. La question et les données

    La brique 1 dit **de quel type** est le défaut. Ici on veut savoir **où** il est, pour envoyer l'opérateur
    sur la bonne zone de la tôle.

    NEU-DET : 1 800 images 200 × 200 px, 300 par type, avec des boîtes annotées. Découpage commun
    `tp.decoupage_neu()` : **même validation (120) et même test (600) que la brique 1**, les 1 080 autres images
    pour l'entraînement. Le type d'une image est celui de son nom de fichier, comme dans la brique 1 ; mais
    certaines images contiennent aussi des boîtes d'un autre type, donc les résultats par type se calculent
    boîte par boîte.
    """)
    return


@app.cell
def _(np, tp):
    dossier_yolo = tp.DONNEES / "neu-yolo-projet"
    config_yolo = dossier_yolo / "config.yaml"
    if not config_yolo.exists():
        # Convertit les annotations du format VOC (.xml) au format YOLO (.txt)
        config_yolo = tp.voc_vers_yolo(tp.DONNEES / "NEU", dossier_yolo, tp.NEU_CLASSES, parties=tp.decoupage_neu())

    noms = tp.NEU_CLASSES
    images_val = tp.lister_images(dossier_yolo, "val")
    images_test = tp.lister_images(dossier_yolo, "test")
    verites_val = [tp.lire_annotations(p) for p in images_val]

    # Type d'une image d'après son nom de fichier (crazing_12.jpg -> crazing)
    def type_image(chemin):
        # next() renvoie le premier type dont le nom correspond au début du fichier
        return next(c for c, nom in enumerate(noms) if chemin.stem.startswith(nom))

    _toutes = [p for partie in ("train", "val", "test") for p in tp.lister_images(dossier_yolo, partie)]
    _melanges = sum(len(np.unique(tp.lire_annotations(p)[1])) > 1 for p in _toutes)
    print(f"{len(_toutes)} images, dont {_melanges} avec plusieurs types de défauts")
    return config_yolo, images_test, images_val, noms, type_image, verites_val


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Mesure et coûts

    Une boîte prédite est correcte si son **IoU avec un défaut annoté atteint 0,3**, quel que soit son type
    (la baseline ne sait pas nommer un défaut). On prend 0,3 plutôt que 0,5 car les contours des défauts sont
    flous.

    Hypothèses de coût : une **fausse alerte** fait perdre environ 30 s à l'opérateur (coût **1**) ; un
    **défaut oublié** peut partir chez le client (coût **10**). Tous les réglages sont choisis pour minimiser ce
    coût sur la validation.
    """)
    return


@app.cell
def _():
    COUT_OUBLI = 10
    COUT_FAUSSE_ALERTE = 1
    SEUIL_IOU = 0.3
    return COUT_FAUSSE_ALERTE, COUT_OUBLI, SEUIL_IOU


@app.cell
def _(COUT_FAUSSE_ALERTE, COUT_OUBLI, SEUIL_IOU, cv2, np):
    # IoU entre deux boîtes [x1, y1, x2, y2]
    def iou(boite_a, boite_b):
        ax1, ay1, ax2, ay2 = boite_a
        bx1, by1, bx2, by2 = boite_b
        # max(0, ...) donne 0 si les boîtes ne se touchent pas
        inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return float(inter / union) if union > 0 else 0.0

    # Une boîte par composante connexe du masque d'au moins aire_min pixels
    def boites_depuis_masque(masque, aire_min):
        # Regroupe les pixels voisins en zones ; connectivity=8 compte aussi les diagonales
        n, _, stats, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8), connectivity=8)
        return [[float(x), float(y), float(x + w), float(y + h)]
                # stats[1:] : on saute la zone 0, qui est le fond
                for x, y, w, h, aire in stats[1:] if aire >= aire_min]

    # Associe les prédictions (par score décroissant) aux vérités libres ; compte tp, fp, fn sur une image
    def evaluer_detections(predictions, verites, seuil_iou=SEUIL_IOU):
        libres = list(range(len(verites)))
        vp = fp = 0
        # Le signe - trie du score le plus grand au plus petit
        for boite, _ in sorted(predictions, key=lambda p: -p[1]):
            ious = [iou(boite, verites[j]) for j in libres]
            if ious and max(ious) >= seuil_iou:
                # np.argmax donne le défaut qui recouvre le mieux ; on le retire pour ne pas le compter deux fois
                libres.pop(int(np.argmax(ious)))
                vp += 1
            else:
                fp += 1
        trouvees = [j not in libres for j in range(len(verites))]
        return {"tp": vp, "fp": fp, "fn": len(libres), "trouvees": trouvees}

    # Additionne les comptes sur toutes les images : précision, rappel, F1 et coût
    def bilan(predictions_par_image, verites_par_image):
        par_image = [evaluer_detections(p, list(v[0])) for p, v in zip(predictions_par_image, verites_par_image)]
        vp, fp, fn = (sum(r[k] for r in par_image) for k in ("tp", "fp", "fn"))
        return {
            "tp": vp, "fp": fp, "fn": fn,
            # max(1, ...) évite une division par zéro
            "precision": vp / max(1, vp + fp),
            "rappel": vp / max(1, vp + fn),
            "f1": 2 * vp / max(1, 2 * vp + fp + fn),
            "cout": COUT_OUBLI * fn + COUT_FAUSSE_ALERTE * fp,
            "par_image": par_image,
        }

    return bilan, boites_depuis_masque


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Baseline classique : écart au fond local

    Un défaut ne ressemble pas au reste de la tôle. On estime le fond par un flou large (`sigma`), on garde les
    pixels qui s'en écartent de plus de `k` écarts-types, on referme le masque (`noyau`) et chaque zone d'au
    moins `aire` pixels donne une boîte. Par rapport au TD 2, on ajoute un léger `lissage` contre le grain de
    la tôle. Les 576 réglages de la grille sont comparés sur la validation.
    """)
    return


@app.cell
def _(boites_depuis_masque, cv2, np, tp):
    # Image en niveaux de gris, en flottants
    def lire_gris(chemin):
        return cv2.cvtColor(tp.lire_image_rgb(chemin), cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Détections de la baseline sur une liste d'images (score fixe à 1 : pas de confiance)
    def baseline(images_gris, sigma, lissage, k, noyau, aire):
        sorties = []
        for gris in images_gris:
            # Taille (0, 0) : OpenCV la calcule tout seul à partir de la force du flou
            lisse = cv2.GaussianBlur(gris, (0, 0), lissage) if lissage > 0 else gris
            ecart = np.abs(lisse - cv2.GaussianBlur(gris, (0, 0), sigma))
            # On garde les pixels bien plus différents du fond que la moyenne
            masque = (ecart > ecart.mean() + k * ecart.std()).astype(np.uint8)
            # Fermeture : bouche les petits trous et relie les zones proches
            masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, np.ones((noyau, noyau), np.uint8))
            sorties.append([(b, 1.0) for b in boites_depuis_masque(masque, aire)])
        return sorties

    return baseline, lire_gris


@app.cell
def _(baseline, bilan, images_val, lire_gris, verites_val):
    # Grille élargie après un premier essai où le meilleur réglage tombait sur un bord
    _grille = [
        {"sigma": s, "lissage": l, "k": k, "noyau": n, "aire": a}
        for s in (5, 10, 25)
        for l in (0, 2, 4)
        for k in (1.0, 1.5, 2.0, 2.5)
        for n in (9, 15, 21, 31)
        for a in (150, 400, 800, 1500)
    ]
    _gris_val = [lire_gris(p) for p in images_val]
    # Teste tous les réglages et garde celui qui a le coût le plus bas (**r passe le dictionnaire comme arguments)
    reglage_baseline, bilan_baseline_val = min(
        ((r, bilan(baseline(_gris_val, **r), verites_val)) for r in _grille), key=lambda e: e[1]["cout"])
    print("réglage retenu :", reglage_baseline)
    return bilan_baseline_val, reglage_baseline


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Deep learning : YOLOv8n fine-tuné

    YOLOv8n est le plus petit YOLO : il s'entraîne sur CPU et suit le rythme d'une ligne. On part des poids
    COCO, images agrandies à 320 px, 30 époques ; Ultralytics garde l'époque la meilleure sur notre validation.
    On compare avec et sans retournement vertical (une tôle retournée reste une tôle).

    Les poids sont sauvegardés dans `projet/poids/` et rechargés s'ils existent (environ 35 min d'entraînement
    par modèle sur CPU sinon).
    """)
    return


@app.cell
def _(config_yolo, mo, pd, shutil, tp):
    dossier_poids = mo.notebook_dir() / "poids"
    dossier_poids.mkdir(exist_ok=True)
    TAILLE = 320

    # Charge les poids sauvegardés, ou entraîne YOLOv8n et sauvegarde ses meilleurs poids et ses courbes
    def modele_yolo(nom, **options):
        chemin = dossier_poids / f"brique2_{nom}.pt"
        if not chemin.exists():
            tp.fixer_graine(0)
            modele = tp.charger_yolo("yolov8n.pt")
            # imgsz = taille des images, batch = images par lot, amp=False = calculs en précision normale
            modele.train(data=str(config_yolo), epochs=30, imgsz=TAILLE, batch=16, workers=0, amp=False,
                         seed=0, deterministic=True, plots=False, verbose=False,
                         project=str(tp.SORTIES / "brique2"), name=nom, exist_ok=True, **options)
            # best.pt contient les poids de la meilleure époque
            shutil.copy(modele.trainer.save_dir / "weights" / "best.pt", chemin)
            shutil.copy(modele.trainer.save_dir / "results.csv", chemin.with_suffix(".csv"))
        courbes = pd.read_csv(chemin.with_suffix(".csv"))
        courbes.columns = [c.strip() for c in courbes.columns]
        # idxmax donne la ligne où le mAP est le plus haut
        meilleure = int(courbes["epoch"][courbes["metrics/mAP50-95(B)"].idxmax()])
        print(f"{nom} : meilleure époque {meilleure}/30, entraînement {courbes['time'].iloc[-1] / 60:.0f} min")
        return tp.charger_yolo(str(chemin))

    modeles = {
        "YOLOv8n": modele_yolo("yolov8n_320"),
        # flipud=0.5 : une image sur deux est retournée verticalement
        "YOLOv8n + retournement vertical": modele_yolo("yolov8n_320_flipud", flipud=0.5),
    }
    return TAILLE, modeles


@app.cell
def _(TAILLE, images_val, modeles, tp):
    predictions_val, temps_inference = {}, {}
    for _nom, _m in modeles.items():
        # Premier passage à vide, pour ne pas compter le démarrage du modèle dans le temps
        tp.predictions_yolo(_m, images_val[:4], taille=TAILLE)
        with tp.Chrono() as _c:
            # conf=0.01 garde presque toutes les boîtes ; agnostique=True enlève les doublons même s'ils sont de types différents
            predictions_val[_nom] = tp.predictions_yolo(_m, images_val, conf=0.01, taille=TAILLE, agnostique=True)
        temps_inference[_nom] = _c.secondes / len(images_val) * 1000
    return predictions_val, temps_inference


@app.cell
def _(bilan, np, verites_val):
    SEUILS = [round(0.05 * k, 2) for k in range(1, 20)]

    # Garde les boîtes dont le score atteint le seuil
    def garder(brutes, seuil):
        return [[(b, s) for b, s in zip(bx, sc) if s >= seuil] for bx, sc, _ in brutes]

    # Bilan de validation pour chaque seuil de confiance
    def courbe(brutes):
        return [bilan(garder(brutes, s), verites_val) for s in SEUILS]

    # Seuil de coût minimal pour un rapport oubli / fausse alerte donné
    def meilleur_seuil(bilans, rapport=10):
        # np.argmin donne la position du coût le plus bas
        return SEUILS[int(np.argmin([rapport * b["fn"] + b["fp"] for b in bilans]))]

    return SEUILS, courbe, garder, meilleur_seuil


@app.cell
def _(
    SEUILS,
    bilan_baseline_val,
    courbe,
    meilleur_seuil,
    mo,
    modeles,
    plt,
    predictions_val,
    reglage_baseline,
    temps_inference,
    tp,
):
    courbes_val = {nom: courbe(predictions_val[nom]) for nom in modeles}
    seuils = {nom: meilleur_seuil(courbes_val[nom]) for nom in modeles}
    nom_retenu = min(modeles, key=lambda n: courbes_val[n][SEUILS.index(seuils[n])]["cout"])
    seuil_retenu = seuils[nom_retenu]

    _fig, _ax = plt.subplots(figsize=(6.5, 3))
    for _nom, _b in courbes_val.items():
        _ax.plot(SEUILS, [x["cout"] for x in _b], label=_nom)
    _ax.axhline(bilan_baseline_val["cout"], color="gray", ls="--", label="baseline")
    _ax.set_xlabel("seuil de confiance")
    _ax.set_ylabel("coût (validation)")
    _ax.legend(fontsize=8)
    _fig.tight_layout()

    _lignes = [("baseline", str(reglage_baseline), bilan_baseline_val)]
    _lignes += [(n, f"seuil {seuils[n]}", courbes_val[n][SEUILS.index(seuils[n])]) for n in modeles]
    _sensibilite = ", ".join(f"{r} → {meilleur_seuil(courbes_val[nom_retenu], r)}" for r in (1, 2, 5, 10, 20))
    mo.vstack([
        _fig,
        tp.tableau([{"méthode": n, "réglage": r, "précision": round(b["precision"], 3),
                     "rappel": round(b["rappel"], 3), "coût": b["cout"]} for n, r, b in _lignes], mo),
        mo.md(f"Retenu : **{nom_retenu}, seuil {seuil_retenu}** ({temps_inference[nom_retenu]:.1f} ms/image sur "
              f"CPU). Seuil selon le coût d'un oubli (en fausses alertes) : {_sensibilite}."),
    ])
    return nom_retenu, seuil_retenu


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Mesure finale sur le test (une seule fois)

    Réglages figés. Les deux méthodes sont mesurées sur les mêmes 600 images, avec le même critère et le même
    coût. Pour YOLO, on mesure aussi le mAP@0.5 avec le type, et le type donné par sa boîte la plus sûre.
    """)
    return


@app.cell
def _(
    TAILLE,
    baseline,
    bilan,
    config_yolo,
    garder,
    images_test,
    lire_gris,
    modeles,
    nom_retenu,
    np,
    reglage_baseline,
    seuil_retenu,
    tp,
    type_image,
):
    verites_test = [tp.lire_annotations(p) for p in images_test]
    types_test = np.array([type_image(p) for p in images_test])
    _brutes = tp.predictions_yolo(modeles[nom_retenu], images_test, conf=0.01, taille=TAILLE, agnostique=True)
    detections_test = {
        "baseline": baseline([lire_gris(p) for p in images_test], **reglage_baseline),
        "YOLO": garder(_brutes, seuil_retenu),
    }
    bilans_test = {nom: bilan(d, verites_test) for nom, d in detections_test.items()}
    # Type de la boîte la plus sûre, ou -1 si aucune boîte
    types_yolo_test = np.array([int(c[np.argmax(s)]) if len(s) else -1 for _, s, c in _brutes])

    # val() calcule les scores officiels de YOLO (mAP), ici sur le test
    _r = modeles[nom_retenu].val(data=str(config_yolo), split="test", imgsz=TAILLE, batch=16, workers=0,
                                 plots=False, verbose=False, project=str(tp.SORTIES / "brique2"), name="test",
                                 exist_ok=True)
    map50_test = float(_r.box.map50)
    ap50_par_classe = dict(zip(_r.box.ap_class_index.tolist(), _r.box.ap50.tolist()))
    return (
        ap50_par_classe,
        bilans_test,
        detections_test,
        map50_test,
        types_test,
        types_yolo_test,
        verites_test,
    )


@app.cell
def _(bilans_test, map50_test, mo, np, tp, types_test, types_yolo_test):
    mo.vstack([
        tp.tableau([{"méthode": n, "précision": round(b["precision"], 3), "rappel": round(b["rappel"], 3),
                     "oublis": b["fn"], "fausses alertes": b["fp"], "coût": b["cout"],
                     "tôles localisées": round(float(np.mean([r["tp"] > 0 for r in b["par_image"]])), 3)}
                    for n, b in bilans_test.items()], mo),
        mo.md(f"YOLO : mAP@0.5 avec le type **{map50_test:.3f}** ; type de l'image bien reconnu sur "
              f"**{np.mean(types_yolo_test == types_test):.1%}** des images (brique 1 : 99,3 %)."),
    ])
    return


@app.cell
def _(ap50_par_classe, bilans_test, mo, noms, np, tp, verites_test):
    # Rappel par type de boîte annotée, et AP@0.5 de YOLO par type
    # np.concatenate met les boîtes de toutes les images dans un seul tableau
    _classes = np.concatenate([v[1] for v in verites_test])
    _trouvees = {n: np.concatenate([r["trouvees"] for r in b["par_image"]]).astype(bool)
                 for n, b in bilans_test.items()}
    tp.tableau([{"type": nom, "boîtes": int((_classes == c).sum()),
                 **{f"rappel {n}": round(float(t[_classes == c].mean()), 3) for n, t in _trouvees.items()},
                 "AP@0.5 YOLO": round(ap50_par_classe.get(c, 0.0), 3)} for c, nom in enumerate(noms)], mo)
    return


@app.cell
def _(
    bilans_test,
    detections_test,
    images_test,
    mo,
    noms,
    tp,
    types_test,
    verites_test,
):
    # Image de test avec les défauts annotés (vert) et les détections de YOLO (rouge)
    def _dessiner(i):
        im = tp.dessiner_boites(tp.Image.open(images_test[i]), verites_test[i][0], classes=[1] * len(verites_test[i][0]))
        det = detections_test["YOLO"][i]
        return tp.dessiner_boites(im, [b for b, _ in det], classes=[0] * len(det), epaisseur=2)

    _pi = bilans_test["YOLO"]["par_image"]
    # Les 4 images avec le plus d'oublis
    _oublis = sorted(range(len(_pi)), key=lambda i: -_pi[i]["fn"])[:4]
    # Les 4 images avec le plus de fausses alertes
    _alertes = sorted(range(len(_pi)), key=lambda i: -_pi[i]["fp"])[:4]
    mo.vstack([
        mo.md("**Cas d'échec de YOLO** (vert : annoté ; rouge : détecté). En haut le plus d'oublis, en bas le plus "
              "de fausses alertes."),
        tp.grille([_dessiner(i) for i in _oublis + _alertes],
                  [f"{noms[types_test[i]]} : {_pi[i]['fn']} oubli(s)" for i in _oublis]
                  + [f"{noms[types_test[i]]} : {_pi[i]['fp']} fausse(s) alerte(s)" for i in _alertes],
                  n_col=4, taille=2.6),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Analyse et fiche de décision

    La plupart des fausses alertes de YOLO ne tombent pas sur de la tôle saine : ce sont des boîtes en double
    ou des morceaux d'un vrai défaut découpé autrement par l'annotateur. Beaucoup d'oublis portent sur des
    défauts diffus (piqûres, craquelures) couverts par une boîte, mais pas avec le même découpage. Le comptage
    boîte par boîte est donc sévère, pour les deux méthodes ; pour l'opérateur, la colonne « tôles
    localisées » compte davantage.

    | Rubrique | Réponse |
    |---|---|
    | Problème métier | Localiser les défauts de surface pour envoyer l'opérateur sur la bonne zone |
    | Baseline classique et son score | Écart au fond local (sigma 10, lissage 2, k 1,5, noyau 15, aire 400) : rappel 44,9 %, précision 44,7 %, 80 % des tôles localisées (test) |
    | Modèle retenu et pourquoi | YOLOv8n fine-tuné, sans retournement vertical : plus faible coût sur la validation (497 contre 581) |
    | Métrique principale et score obtenu | Coût (10 par oubli, 1 par fausse alerte) à IoU ≥ 0,3. Test : rappel 92,7 %, précision 46,5 %, coût 2 585 contre 8 729 pour la baseline (− 70 %), 99 % des tôles localisées, mAP@0.5 0,751 |
    | Seuil ou réglage retenu, justification métier | Seuil 0,10, qui minimise le coût sur la validation. Si un oubli coûtait autant qu'une fausse alerte, il remonterait à 0,35 |
    | Coût (annotation, entraînement, inférence, matériel) | 1 080 images annotées en boîtes ; entraînement 35 min sur CPU ; inférence de 13 à 70 ms par image sur CPU selon la charge de la machine (4 exécutions), largement assez pour une ligne |
    | Principaux cas d'échec | Craquelures (AP 0,41) et calamine (AP 0,61), aux contours flous ; 2,6 fausses alertes par image, surtout des boîtes en double |
    | Le deep learning est-il justifié ici ? | Oui : rappel doublé (45 % → 93 %) à précision égale, et YOLO retrouve aussi le type (99,3 %) |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Non, sous conditions : aucune tôle saine dans les données (taux de fausses alertes réel inconnu), boîtes en double à réduire, entraînement pas convergé (meilleure époque = 30), pas de test en conditions dégradées |
    """)
    return


if __name__ == "__main__":
    app.run()
