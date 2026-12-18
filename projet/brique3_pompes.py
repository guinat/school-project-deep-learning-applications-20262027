import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="Usine 4.0 - Brique à nommer",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from sklearn.metrics import average_precision_score
    from torch import nn

    # dossier outils/ à la racine, un niveau au dessus de projet/
    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    debut_brique = time.perf_counter()  # pour mesurer duree de la brique
    POIDS = Path(mo.notebook_dir()) / "poids"  # poids des réseaux appris
    return POIDS, average_precision_score, mo, nn, np, plt, torch, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet Usine 4.0 — Brique 3 : Surveillance des pompes

    **Membres :** Elyes DOS SANTOS, Nathan GUIHOT, Faïkidine AHMED, Arno GUILLARME, Clement OTERO

    Cette brique part de l'étape 9 du TD 3 (anticiper les pannes d'une pompe) et la complète pour répondre au sujet.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. La question et les données

    ### 1.1 La question
    L'usine veut être prévenue quand une pompe commence à mal fonctionner, assez tôt pour intervenir mais en évitant déranger les techniciens pour rien.

    ### 1.2 Les données
    **SKAB** : Une pompe de banc d'essai, 8 capteurs (2 de vibrations, courant, pression, 2 de températures, tension, débit), une mesure par seconde. Chaque fichier est une **expérience** d'environ 20 minutes : la pompe démarre, puis les expérimentateurs provoquent une panne (colonne `anomaly` = 1). `valve1` : 16 expériences, `valve2` : 4, `other` : 14 pannes d'autres types, `anomaly-free` : un enregistrement sans panne.

    ### 1.3 Point de départ
    L'étape 9 du TD 3 apprend le "normal" de deux façons : sur l'enregistrement `anomaly-free` (protocole A), ou sur les 400 premières secondes de chaque expérience, avant la panne (protocole B). Au TD 3, sur `valve1`, l'autoencodeur obtenait une AP de 0.74 en A et de 0.946 en B.

    La figure ci-dessous montre pourquoi A perd (piste 1 du TD 3) : la pompe ne tournait pas au même réglage. Son débit vaut environ 125 dans `anomaly-free` (enregistré le 08/02), et environ 32 au début des expériences `valve1` (le 09/03). Un "normal" appris sur un autre réglage trouve toute l'expérience anormale, panne ou pas. On garde
    du coup le protocole B
    """)
    return


@app.cell(hide_code=True)
def _(plt, tp):
    skab = tp.charger_skab() 
    CAPTEURS = tp.SKAB_CAPTEURS
    TAILLE, PAS = 32, 4 #

    # débit pendant les 400 premières secondes vs les XPs 0 à 7 de valve1
    _debit = "Volume Flow RateRMS"
    _fig, _ax = plt.subplots(figsize=(7, 2.8))
    _ax.plot(skab["anomaly-free"][_debit][:400].to_numpy(), color="tab:blue", lw=0.8, label="anomaly-free (08/02)")
    for _i, _df in enumerate(skab["valve1"][:8]):
        _ax.plot(_df[_debit][:400].to_numpy(), color="tab:orange", lw=0.6, alpha=0.7,
                 label="valve1 0 à 7 (09/03)" if _i == 0 else None)
    _ax.set_ylim(0, 140)
    _ax.set_xlabel("seconde depuis le début de l'enregistrement")
    _ax.set_ylabel("débit")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    _fig
    return CAPTEURS, PAS, TAILLE, skab


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Découpage et mesure

    ### 2.1 Découpage

    L'étape 9 (TD3) mesure sur les expériences qui ont servi à apprendre et ne fixe pas de seuil. Ici, une validation servira du coup à tout régler, et un test, mesuré à la fin, donnera le résultat. Deux fenêtres voisines ont 28 secondes en commun : si l'une était en validation et l'autre en test, le test porterait sur des secondes déjà vues. On évite ça en découpant **par expérience entière** : aucune fenêtre du test ne partage une seconde avec la validation.

    | Partie | Expériences | Rôle |
    |---|---|---|
    | validation | `valve1` 0 à 7 | apprendre le normal (lignes 0 à 399) et tout régler |
    | test | `valve1` 8 à 15 | mesurer une seule fois, à la fin, réglages figés |
    | vérification | `valve2` 0 à 3, `other` sauf `other/2` | voir si le système reconnaît d'autres pannes |

    Comme au protocole B, chaque expérience est mise à l'échelle avec la moyenne et l'écart-type de **ses propres** 400 premières lignes : calibrage au démarrage de la pompe, qui n'utilise aucune ligne en panne. Seul hic `other/2` : sa panne commence dès la ligne 104 donc écartée.

    **Hypothèse :** la pompe est normale pendant les 400 secondes qui suivent chaque démarrage. Dans `valve1` et `valve2`, la panne ne commence jamais avant la ligne 560.
    """)
    return


@app.cell(hide_code=True)
def _(CAPTEURS, PAS, TAILLE, np, skab, tp):
    LIGNES_NORMALES = 400  # début xp avant panne (protocole B)


    def preparer_experience(df, nom):

        valeurs = df[CAPTEURS].to_numpy(dtype=np.float32)

        # calibrage : moyenne et écart-type 
        moyenne = valeurs[:LIGNES_NORMALES].mean(axis=0)
        ecartType = valeurs[:LIGNES_NORMALES].std(axis=0) + 1e-8
        valeurs = (valeurs - moyenne) / ecartType

        panne = df["anomaly"].to_numpy().astype(int)
        lignes_panne = np.flatnonzero(panne)

        X = tp.fenetres_glissantes(valeurs[LIGNES_NORMALES:], TAILLE, PAS)

        return {
            "nom": nom,
            "normal": tp.fenetres_glissantes(valeurs[:LIGNES_NORMALES], TAILLE, PAS),  # apprendre le normal
            "X": X,  # fenêtres à juger (lignse >= 400)

            # une fenêtre est "en panne" si plus de la moitié de ses lignes le sont
            "y": (tp.fenetres_glissantes(panne[LIGNES_NORMALES:], TAILLE, PAS).mean(axis=1) > 0.5).astype(int),

            "fin": LIGNES_NORMALES + np.arange(len(X)) * PAS + TAILLE - 1,  # dernière ligne de chaque fenêtre
            "temps": df["datetime"].to_numpy(),
            "debut_panne": int(lignes_panne[0]),
            "fin_panne": int(lignes_panne[-1]),
        }


    validation = [preparer_experience(skab["valve1"][i], f"valve1/{i}") for i in range(8)]
    test = [preparer_experience(skab["valve1"][i], f"valve1/{i}") for i in range(8, 16)]

    # skab["other"][0] est other/1.csv ; other/2 écartée
    verification = [preparer_experience(df, f"valve2/{i}") for i, df in enumerate(skab["valve2"])]
    verification += [preparer_experience(df, f"other/{i + 1}") for i, df in enumerate(skab["other"]) if i + 1 != 2]
    print(f"validation : {len(validation)} expériences, test : {len(test)}, vérification : {len(verification)}")
    return test, validation, verification


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 Mesure

    Chaque fenêtre de 32 secondes reçoit un score : plus il est haut, plus la pompe s'éloigne de son normal et une alerte part quand le score dépasse le seuil sur **n fenêtres de suite** (n ∈ [1,5] et se choisit avec le seuil) : pour éviter d'alerter sur un seul pic.

    On compte, expérience par expérience : si la panne est vue, le **délai** entre le début de la panne et la première alerte (calculé avec la colonne `datetime`, car il manque parfois des secondes), et les **fausses alertes**, qui partent alors que la pompe est normale, avant ou après la panne.

    **Les coûts** (une hypothèse, la même que pour les tôles brique 2) : une fausse alerte coûte **1** (technicien se déplace pour rien), une panne ratée coûte **10** (la pompe casse, ça coupe la ligne c'est plus grave). Le seuil et n sont ceux qui donnent le coût le plus bas ; à coût égal, le plus petit délai. L'**AP** complète : un détecteur au hasard obtiendrait la part de fenêtres en panne.

    ### 2.3 Comparaison des méthodes

    Pour comparer deux méthodes, on apprend et on choisit le seuil sur `valve1` 0 à 3, on mesure sur 4 à 7, puis l'inverse, et on additionne (`evaluer`). Chaque expérience est ainsi jugée par un détecteur qui ne l'a jamais vue, comme ce sera le cas au test. Les tableaux des parties 3 et 4 se lisent dans cet ordre : le coût, puis le délai.
    """)
    return


@app.cell(hide_code=True)
def _(average_precision_score, np, validation):
    COUT_PANNE_RATEE = 10  # panne non vue, grave
    COUT_FAUSSE_ALERTE = 1  # technicien se déplace pour rien
    CHOIX_N = (1, 2, 3, 4, 5)  # nb de fenêtres de suite au-dessus


    def alertes(scores, seuil, n):
        en_alerte = np.zeros(len(scores), dtype=bool)
        suite = 0 #init
        for k in range(len(scores)):
            suite = suite + 1 if scores[k] > seuil else 0
            en_alerte[k] = suite >= n
        return en_alerte


    def bilan_experience(e, scores, seuil, n):
        """panne vue, délai, fausses alertes."""
        en_alerte = alertes(scores, seuil, n)

        # une alerte = le début d'une suite de n fenêtres en alerte 
        departs = e["fin"][en_alerte & ~np.r_[False, en_alerte[:-1]]]
        avant, apres = int((departs < e["debut_panne"]).sum()), int((departs > e["fin_panne"]).sum())
        pendant = en_alerte & (e["fin"] >= e["debut_panne"]) & (e["fin"] <= e["fin_panne"])
        if not pendant.any():
    
            return {"expérience": e["nom"], "panne vue": False, "délai (s)": None, "fausses alertes": avant + apres,
                    "avant la panne": avant, "après la panne": apres, "fenêtre d'alerte": None}
        k = int(np.argmax(pendant))  # première fenêtre en alerte pendant la panne
        delai = (e["temps"][e["fin"][k]] - e["temps"][e["debut_panne"]]) / np.timedelta64(1, "s")
        return {"expérience": e["nom"], "panne vue": True, "délai (s)": float(delai), "fausses alertes": avant + apres,
                "avant la panne": avant, "après la panne": apres, "fenêtre d'alerte": k}


    def bilan(experiences, scores, seuil, n, cout_panne=COUT_PANNE_RATEE):
        """Ensemble des bilans d'expériences et calcule du coût"""
        parXp = [bilan_experience(e, s, seuil, n) for e, s in zip(experiences, scores)]

        ratees = sum(not b["panne vue"] for b in parXp)
        fausses = sum(b["fausses alertes"] for b in parXp)
        delais = [b["délai (s)"] for b in parXp if b["panne vue"]]

        return {"pannes vues": len(parXp) - ratees, "fausses alertes": fausses,
                "délai moyen (s)": float(np.mean(delais)) if delais else None,
                "coût": cout_panne * ratees + COUT_FAUSSE_ALERTE * fausses, "par expérience": parXp}


    def choisir_seuil(experiences, scores, cout_panne=COUT_PANNE_RATEE):
        """Seuil et n de coût minimal sur ces expériences, si coût égal, le plus petit délai moyen."""

        candidats = np.unique(np.quantile(np.concatenate(scores), np.linspace(0.3, 0.999, 300)))
        meilleur = None

        for n in CHOIX_N:
            for seuil in candidats:
                b = bilan(experiences, scores, seuil, n, cout_panne)
                cle = (b["coût"], b["délai moyen (s)"] if b["pannes vues"] else 1e9)
                if meilleur is None or cle < meilleur[0]:
                    meilleur = (cle, float(seuil), n)
        return meilleur[1], meilleur[2]


    def ap(experiences, scores):
        y = np.concatenate([e["y"] for e in experiences])
        return round(float(average_precision_score(y, np.concatenate(scores))), 3)


    def noter(apprendre, apprentissage, a_juger, capteurs, cle):
        """Apprend le normal sur les fenêtres normales des expériences d'apprentissage, puis note les fenêtres à juger.

        Forme des méthodes : apprendre(fenêtres normales, cle) renvoie une fonction de score.
        cle nomme les expériences d'apprentissage (par exemple "valve1-0-3") : elle sert à nommer les poids sauvegardés."""
        normal = np.concatenate([e["normal"][:, :, capteurs] for e in apprentissage])
        score = apprendre(normal, cle)
        return [score(e["X"][:, :, capteurs]) for e in a_juger]


    def evaluer(nom, apprendre, capteurs):
        """apprendre et régler sur valve1 0 à 3, mesurer sur 4 à 7, puis inverse : une ligne de tableau."""
        vues, fausses, delais, aps = 0, 0, [], []
        for a, b, cle in ((validation[:4], validation[4:], "valve1-0-3"), (validation[4:], validation[:4], "valve1-4-7")):
            seuil, n = choisir_seuil(a, noter(apprendre, a, a, capteurs, cle))
            scores_b = noter(apprendre, a, b, capteurs, cle)
            r = bilan(b, scores_b, seuil, n)
            vues, fausses = vues + r["pannes vues"], fausses + r["fausses alertes"]
            delais += [x["délai (s)"] for x in r["par expérience"] if x["panne vue"]]
            aps.append(ap(b, scores_b))
        return {"réglage": nom, "pannes vues": f"{vues}/8", "fausses alertes": fausses,
                "délai moyen (s)": round(float(np.mean(delais)), 1) if delais else None,
                "coût": COUT_PANNE_RATEE * (8 - vues) + COUT_FAUSSE_ALERTE * fausses, "AP": round(float(np.mean(aps)), 3)}


    hasard = round(float(np.concatenate([e["y"] for e in validation]).mean()), 3)
    print(f"AP d'un détecteur au hasard sur la validation : {hasard}")
    return ap, bilan, choisir_seuil, evaluer, noter


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. La baseline classique

    Avant de choisir une méthode, on regarde les capteurs : lesquels s'éloignent de leur niveau du démarrage, avant la panne et pendant la panne ? Le tableau donne l'écart moyen de chaque capteur, en écarts-types, sur la validation.
    """)
    return


@app.cell(hide_code=True)
def _(CAPTEURS, mo, np, tp, validation):
    _lignes = []
    for _c, _nom in enumerate(CAPTEURS):
        _avant = np.concatenate([e["X"][e["fin"] < e["debut_panne"], :, _c].ravel() for e in validation])
        _pendant = np.concatenate([e["X"][e["y"] == 1, :, _c].ravel() for e in validation])
        _lignes.append({"capteur": _nom, "avant panne": round(float(_avant.mean()), 2),
                        "pendant la panne": round(float(_pendant.mean()), 2)})
    tp.tableau(_lignes, mo)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Les deux températures s'éloignent déjà de leur niveau du démarrage **avant** la panne (−0.87 et −1.44) : l'eau change de température pendant l'expérience, sans rapport avec la panne. Le débit ne bouge pas avant la panne (0.04) et chute pendant (−2.82) : c'est lui qui porte la panne de vanne.

    **Essai 1 : les méthodes classiques, sur trois choix de capteurs** (les 8, sans les températures, le débit seul), avec les réglages (cf TD 3) :

    - **l'écart à la normale** : la règle la plus simple, rien à apprendre. Pour chaque capteur, son écart moyen sur la fenêtre ; le score est le plus grand de ces écarts ;
    - **l'ACP et l'Isolation Forest** ;
    - **prévision naïve + régression Ridge**, utilisées comme détecteurs : dans chaque fenêtre, on prévoit les 8 dernières secondes à partir des 24 premières ; si la prévision se trompe beaucoup, la fenêtre est anormale.
    """)
    return


@app.cell(hide_code=True)
def _(CAPTEURS, evaluer, mo, np, tp):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.linear_model import Ridge

    TOUS = list(range(len(CAPTEURS)))
    SANS_TEMPERATURES = [c for c, nom in enumerate(CAPTEURS) if nom not in ("Temperature", "Thermocouple")]
    DEBIT = [CAPTEURS.index("Volume Flow RateRMS")]
    ENTREE, HORIZON = 24, 8  # dans 32 s : prévoir les 8 dernières sec à partir des 24 premières


    def aplatir(X):
        return X.reshape(len(X), -1)  # -> (N, 32 x capteurs)


    def ecart(normal, cle):
        return lambda X: np.abs(X.mean(axis=1)).max(axis=1)


    def pca(variance):
        def apprendre(normal, cle):
            modele = PCA(variance, random_state=0).fit(aplatir(normal))
            # erreur de reconstruction de la fenêtre
            return lambda X: ((aplatir(X) - modele.inverse_transform(modele.transform(aplatir(X)))) ** 2).mean(axis=1)
        return apprendre


    def foret(graine):
        def apprendre(normal, cle):
            modele = IsolationForest(n_estimators=200, random_state=graine).fit(aplatir(normal))
            return lambda X: -modele.score_samples(aplatir(X))  # plus c'est haut, plus la fenêtre est isolée
        return apprendre


    def par_capteur(X):
        """chaque capteur de chaque fenêtre devient une série"""
        return X.transpose(0, 2, 1).reshape(-1, X.shape[1])


    def erreur_prevision(X, prevoir):
        """Score d'une fenêtre : erreur quadratique de la prévision des 8 dernières secondes, moyennée sur ses capteurs."""
        s = par_capteur(X)
        erreur = ((prevoir(s[:, :ENTREE]) - s[:, ENTREE:]) ** 2).mean(axis=1)
        return erreur.reshape(len(X), X.shape[2]).mean(axis=1)


    def prevision_naive(X, horizon):
        """Répète la dernière valeur observée."""
        return np.repeat(X[:, -1:], horizon, axis=1)


    def naive(normal, cle):
        return lambda X: erreur_prevision(X, lambda s: prevision_naive(s, HORIZON))


    def ridge(alpha):
        def apprendre(normal, cle):
            s = par_capteur(normal)
            modele = Ridge(alpha=alpha).fit(s[:, :ENTREE], s[:, ENTREE:])
            return lambda X: erreur_prevision(X, modele.predict)
        return apprendre


    # Essai 1
    _methodes = {"écart à la normale": ecart, "PCA 0.9": pca(0.9), "Isolation Forest (graine 0)": foret(0),
                 "prévision naïve": naive, "Ridge (alpha 10)": ridge(10)}
    _choix = {"8 capteurs": TOUS, "sans les températures": SANS_TEMPERATURES, "débit seul": DEBIT}
    essai_classiques = [evaluer(f"{nom}, {lib}", m, caps) for lib, caps in _choix.items() for nom, m in _methodes.items()]
    tp.tableau(essai_classiques, mo)
    return (
        DEBIT,
        ENTREE,
        HORIZON,
        SANS_TEMPERATURES,
        TOUS,
        ecart,
        erreur_prevision,
        foret,
        par_capteur,
        pca,
        ridge,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Résultats Essai 1 :**

    - Sur les 8 capteurs, aucune méthode n'est utilisable : toutes ratent au moins une panne, sauf la PCA (8/8, mais 9 fausses alertes). Les coûts vont de 9 à 51.
    - Sans les températures, l'écart à la normale passe d'un coût de 15 à 5. Il reste 5 fausses alertes.
    - Sur le débit seul, l'écart à la normale voit les 8 pannes avec 1 seule fausse alerte (coût 1, 55.0 s). L'Isolation Forest fait 3 fausses alertes, mais alerte plus tôt (43.5 s).
    - Les deux prévisions restent mauvaises, même sur le débit seul (coût 33 pour la naïve, 13 pour le Ridge).
    - La PCA 0.9 fait moins bien sur le débit seul (5/8) : garder 90 % de la variance d'un seul capteur, c'est garder presque toute la fenêtre, panne comprise.

    Si c'est juste un soucis de réglages, **Essai 2 : régler la PCA (variance gardée), l'Isolation Forest (graine) et le Ridge (régularisation alpha)**, sur le débit seul.
    """)
    return


@app.cell(hide_code=True)
def _(DEBIT, evaluer, foret, mo, pca, ridge, tp):
    essai_reglages = [
        *[evaluer(f"PCA {v}, débit seul", pca(v), DEBIT) for v in (0.3, 0.1)],
        *[evaluer(f"Isolation Forest graine {g}, débit seul", foret(g), DEBIT) for g in (1, 2)],
        *[evaluer(f"Ridge alpha {a}, débit seul", ridge(a), DEBIT) for a in (100, 1000)],
    ]
    tp.tableau(essai_reglages, mo)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Results Essai 2 :**

    - PCA : garder moins de variance aide (8/8 à 0.1), mais il reste 6 fausses alertes.
    - Isolation Forest : 3 (essai 1), 2 puis 5 fausses alertes selon la graine (0, 1, 2), son résultat est hasardeux
    - Ridge : il faut une forte régularisation (alpha 1000 : 8/8, 2 fausses alertes). Le Ridge prévoit alors presque le niveau normal : son erreur mesure l'écart à ce niveau, comme l'écart à la normale.

    **Conclusion : on retiendra l'écart du débit seul.**
    C'est le coût le plus bas des deux essais (8/8, 1 fausse alerte), sans apprentissage, donc sans graine. En langage métier : "le débit moyen des 32 dernières secondes s'écarte trop de son niveau du démarrage".

    Isolation Forest (graine 1) et le Ridge (alpha 1000) alertent environ 9 s plus tôt, pour une fausse alerte de plus : sur 8 expériences, cet écart n'est pas significatif, on garde la règle la plus simple. C'est elle que le deep learning doit battre.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. L'approche par deep learning

    On reprend les réseaux du TD 3, sans changer leur architecture :

    - **autoencodeur convolutif** (étape 5 et 9) : il compresse une fenêtre puis la reconstruit. Il n'apprend que sur des fenêtres normales : il reconstruit donc mal une panne, et son erreur de reconstruction (`erreur_reconstruction`) sert de score. 30 époques, lr 2e-3
    - **autoencodeur LSTM** (test, suggéré à "aller plus loin")
    - **les trois réseaux de prévision (étape 4)** (LSTM, TCN, PatchTST), avec et sans la normalisation par fenêtre. Comme Ridge ici : ils prévoient les 8 dernières secondes de chaque fenêtre à partir des 24 premières, sur le débit seul (le meilleur pour Ridge), et l'erreur sert de score. Seules les tailles changent (24 et 8 au lieu de 96 et 24, patchs de 8 points au lieu de 16).

    Pour chaque réseau, la graine est fixée **avant** sa création (ses poids de départ en dépendent), et les poids appris sont sauvegardés dans `projet/poids/`, puis rechargés s'ils existent.

    ...
    """)
    return


@app.cell
def _(ENTREE, HORIZON, nn, torch):
    class AutoencodeurConv(nn.Module):
        def __init__(self, canaux):
            super().__init__()
            self.encodeur = nn.Sequential(
                nn.Conv1d(canaux, 16, 5, stride=2, padding=2), nn.ReLU(), # longueur/2
                nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(), # encore /2
                nn.Conv1d(32, 8, 3, padding=1)) # 8 chanels
            self.decodeur = nn.Sequential(
                nn.ConvTranspose1d(8, 32, 4, stride=2, padding=1), nn.ReLU(), # longueur*2
                nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
                nn.Conv1d(16, canaux, 3, padding=1))

        def forward(self, x): # x : (lot, temps, canaux)
            code = self.encodeur(x.transpose(1, 2))
            return self.decodeur(code).transpose(1, 2)


    def erreur_reconstruction(modele, X):
        """Erreur quadratique moyenne par fenêtre : tableau numpy, forme (N,)"""
        parametre = next(modele.parameters(), None) # None si aucun paramètre
        appareil = parametre.device if parametre is not None else "cpu"
        x = torch.tensor(X, dtype=torch.float32, device=appareil)
        with torch.no_grad():
            reconstruction = modele(x)
            erreurs = ((x - reconstruction) ** 2).mean(dim=(1, 2))
        return erreurs.cpu().numpy()


    class AutoencodeurLSTM(nn.Module):
        """Encodeur LSTM -> état caché final, répété sur la longueur -> décodeur LSTM -> couche linéaire"""
        def __init__(self, canaux, cache=32):
            super().__init__()
            self.encodeur = nn.LSTM(canaux, cache, batch_first=True)
            self.decodeur = nn.LSTM(cache, cache, batch_first=True)
            self.sortie = nn.Linear(cache, canaux)

        def forward(self, x):  # x : (lot, temps, canaux)
            _, (h, _) = self.encodeur(x)
            y, _ = self.decodeur(h[-1].unsqueeze(1).repeat(1, x.shape[1], 1))
            return self.sortie(y)


    class PrevisionLSTM(nn.Module):
        def __init__(self, cache=64):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=cache, batch_first=True)
            self.tete = nn.Linear(cache, HORIZON)

        def forward(self, x):  # x : (lot, 24)
            sorties, _ = self.lstm(x.unsqueeze(-1))
            return self.tete(sorties[:, -1])


    class ConvCausale(nn.Module):
        def __init__(self, canaux_entree, canaux_sortie, noyau, dilatation):
            super().__init__()
            self.marge = (noyau - 1) * dilatation
            self.conv = nn.Conv1d(canaux_entree, canaux_sortie, noyau, dilation=dilatation)

        def forward(self, x):  #x : (lot, canaux, temps)
            x = nn.functional.pad(x, (self.marge, 0))
            return self.conv(x)


    class BlocTCN(nn.Module):
        def __init__(self, canaux_entree, canaux, dilatation):
            super().__init__()
            self.conv1 = ConvCausale(canaux_entree, canaux, 3, dilatation)
            self.conv2 = ConvCausale(canaux, canaux, 3, dilatation)
            self.raccourci = nn.Conv1d(canaux_entree, canaux, 1) if canaux_entree != canaux else nn.Identity()
            self.dropout = nn.Dropout(0.1)

        def forward(self, x):
            y = self.dropout(torch.relu(self.conv1(x)))
            y = self.dropout(torch.relu(self.conv2(y)))
            return torch.relu(y + self.raccourci(x))


    class PrevisionTCN(nn.Module):
        def __init__(self, canaux=32, n_blocs=5):
            super().__init__()
            self.blocs = nn.Sequential(*[BlocTCN(1 if i == 0 else canaux, canaux, 2**i) for i in range(n_blocs)])
            self.tete = nn.Linear(canaux, HORIZON)

        def forward(self, x):
            y = self.blocs(x.unsqueeze(1))
            return self.tete(y[:, :, -1])


    def decouper_en_patches(x, taille, pas):
        return x.unfold(1, taille, pas)


    class PrevisionPatchTST(nn.Module): # patches 8 points décalés de 4
        def __init__(self, taille_patch=8, pas=4, dim=64):
            super().__init__()
            self.taille_patch, self.pas = taille_patch, pas
            n_patches = (ENTREE - taille_patch) // pas + 1
            self.projection = nn.Linear(taille_patch, dim)
            self.position = nn.Parameter(torch.zeros(1, n_patches, dim))
            couche = nn.TransformerEncoderLayer(dim, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True)
            self.transformer = nn.TransformerEncoder(couche, num_layers=2)
            self.tete = nn.Linear(n_patches * dim, HORIZON)

        def forward(self, x):
            patches = decouper_en_patches(x, self.taille_patch, self.pas)
            tokens = self.projection(patches) + self.position
            return self.tete(self.transformer(tokens).flatten(1))


    class PrevisionNormalisee(nn.Module):
        def __init__(self, modele):
            super().__init__()
            self.modele = modele

        def forward(self, x):
            dernier = x[:, -1:]
            return self.modele(x - dernier) + dernier


    return (
        AutoencodeurConv,
        AutoencodeurLSTM,
        PrevisionLSTM,
        PrevisionNormalisee,
        PrevisionPatchTST,
        PrevisionTCN,
        erreur_reconstruction,
    )


@app.cell
def _(
    AutoencodeurConv,
    ENTREE,
    POIDS,
    PrevisionNormalisee,
    erreur_prevision,
    erreur_reconstruction,
    evaluer,
    np,
    par_capteur,
    torch,
    tp,
):
    def autoencodeur(graine=0, lr=2e-3, capteur_score=None, classe=None):
        """Autoencodeur au même format que les méthodes classiques plus haut (a30 époques)."""
        classe = classe or AutoencodeurConv

        def apprendre(normal, cle):
            prefixe = "ae" if classe is AutoencodeurConv else classe.__name__
            chemin = POIDS / f"brique3_{prefixe}_{normal.shape[2]}capteurs_30ep_lr{lr}_graine{graine}_{cle}.pt"
            tp.fixer_graine(graine)  # avant création du modèle : ses poids de départ en dépendent
            modele = classe(normal.shape[2])
            if chemin.exists():
                modele.load_state_dict(torch.load(chemin, map_location="cpu"))
            else:
                modele, _ = tp.entrainer_autoencodeur(modele, normal, epoques=30, lr=lr)
                POIDS.mkdir(exist_ok=True)
                torch.save(modele.cpu().state_dict(), chemin)
            modele = modele.cpu().eval()

            def score(X):
                if capteur_score is None:
                    return erreur_reconstruction(modele, X)
                return erreur_par_capteur(modele, X)[:, capteur_score]
            score.modele = modele  # gardé pour savoir quel capteur est mal reconstruit
            return score
        return apprendre


    def erreur_par_capteur(modele, X):
        """Comme erreur_reconstruction, mais moyenne sur le temps seulement : une erreur par fenêtre et par capteur (N, capteurs)."""
        x = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            return ((x - modele(x)) ** 2).mean(dim=1).numpy()


    def reseau_prevision(classe, normalise=False, graine=0):
        """Un réseau de prévision, au même format (score : erreur de prévision, comme pour le Ridge)."""
        def apprendre(normal, cle):
            version = "norm" if normalise else "brut"
            chemin = POIDS / f"brique3_{classe.__name__}_{version}_{normal.shape[2]}capteurs_graine{graine}_{cle}.pt"
            tp.fixer_graine(graine)
            modele = PrevisionNormalisee(classe()) if normalise else classe()
            if chemin.exists():
                modele.load_state_dict(torch.load(chemin, map_location="cpu"))
            else:
                s = par_capteur(normal)
                ordre = np.random.default_rng(graine).permutation(len(s))
                va, tr = ordre[: len(s) // 5], ordre[len(s) // 5:]  # 20% des séries normales pour garder la meilleure époque
                modele, _ = tp.entrainer_prevision(modele, s[tr, :ENTREE], s[tr, ENTREE:], s[va, :ENTREE], s[va, ENTREE:])
                POIDS.mkdir(exist_ok=True)
                torch.save(modele.cpu().state_dict(), chemin)
            modele = modele.cpu().eval()

            def prevoir(serie):
                with torch.no_grad():
                    return modele(torch.tensor(serie, dtype=torch.float32)).numpy()
            return lambda X: erreur_prevision(X, prevoir)
        return apprendre


    def sur_5_graines(nom, methode, capteurs):
        """evalue avec graines 0 à 4 (methode(graine) renvoie la méthode) : une ligne de tableau"""
        lignes = [evaluer(nom, methode(g), capteurs) for g in range(5)]
        return {"réglage": nom,
                "pannes vues (graines 0 à 4)": " ".join(l["pannes vues"][0] for l in lignes),
                "fausses alertes (graines 0 à 4)": " ".join(str(l["fausses alertes"]) for l in lignes),
                "coût moyen": round(float(np.mean([l["coût"] for l in lignes])), 1),
                "délai moyen (s)": round(float(np.mean([l["délai moyen (s)"] for l in lignes])), 1),
                "AP moyenne": round(float(np.mean([l["AP"] for l in lignes])), 3)}


    return autoencodeur, erreur_par_capteur, reseau_prevision, sur_5_graines


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Essai 3 : tous les réseaux du TD 3** réglés comme au TD 3 (graine 0)
    """)
    return


@app.cell(hide_code=True)
def _(
    AutoencodeurLSTM,
    DEBIT,
    PrevisionLSTM,
    PrevisionPatchTST,
    PrevisionTCN,
    SANS_TEMPERATURES,
    TOUS,
    autoencodeur,
    evaluer,
    mo,
    reseau_prevision,
    tp,
):
    essai_reseaux = [
        evaluer("Autoencodeur TD 3, 8 capteurs", autoencodeur(), TOUS),
        evaluer("Autoencodeur TD 3, sans les températures", autoencodeur(), SANS_TEMPERATURES),
        evaluer("Autoencodeur LSTM, sans les températures", autoencodeur(classe=AutoencodeurLSTM), SANS_TEMPERATURES),
        *[evaluer(f"prévision {classe.__name__[9:]}{', normalisée par fenêtre' if norm else ''}, débit seul",
                  reseau_prevision(classe, norm), DEBIT)
          for classe in (PrevisionLSTM, PrevisionTCN, PrevisionPatchTST) for norm in (False, True)],
    ]
    tp.tableau(essai_reseaux, mo)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Résultat de l'essai 3 :**

    - Deux réseaux voient les 8 pannes avec le coût le plus bas (6) : l'autoencodeur du TD 3 sans les températures (51.4 s, AP 0.917) et le PatchTST sur le débit seul (36.9 s, AP 0.885). Comme pour les méthodes classiques, retirer les températures aide l'autoencodeur (AP de 0.768 à 0.917).
    - Les autres réseaux de prévision et l'autoencodeur LSTM ratent au moins une panne.
    - La normalisation par fenêtre, qui aidait la prévision au TD 3, fait chuter l'AP (de 0.88-0.89 à 0.63-0.66) : elle retire à chaque fenêtre son niveau, alors que la panne de vanne est justement une baisse du niveau du débit.

    Aucun réseau n'approche la référence (coût 1). Et un réseau part de poids tirés au hasard : la graine 0 n'est qu'un tirage.
    **Essai 4 : les deux meilleurs réseaux, avec 5 graines (0 à 4).**
    """)
    return


@app.cell(hide_code=True)
def _(
    DEBIT,
    PrevisionPatchTST,
    SANS_TEMPERATURES,
    autoencodeur,
    mo,
    reseau_prevision,
    sur_5_graines,
    tp,
):
    essai_graines = [
        sur_5_graines("Autoencodeur TD 3, sans les températures", lambda g: autoencodeur(graine=g), SANS_TEMPERATURES),
        sur_5_graines("prévision PatchTST, débit seul", lambda g: reseau_prevision(PrevisionPatchTST, graine=g), DEBIT),
    ]
    tp.tableau(essai_graines, mo)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Résultat de l'essai 4 :**
    Les deux réseaux dépendent de leur graine.

    - PatchTST rate une panne avec 4 graines sur 5 (coût moyen 13.2) : son résultat de l'essai 3 était un tirage favorable.
    - L'autoencodeur voit les 8 pannes avec 4 graines sur 5, mais fait de 4 à 15 fausses alertes selon la graine (coût moyen 10.8).

    On garde l'autoencodeur (du TD 3) : il est le meilleur des deux, et comme il reconstruit tous les capteurs, il pourra dire quel capteur explique une alerte. Reste à comprendre d'où viennent ses fausses alertes. Le tableau suivant donne la part de chaque capteur dans son erreur, avant la panne et pendant la panne, sur la validation.
    """)
    return


@app.cell(hide_code=True)
def _(
    CAPTEURS,
    SANS_TEMPERATURES,
    autoencodeur,
    erreur_par_capteur,
    mo,
    np,
    tp,
    validation,
):
    # autoencoder (sans températures, graine 0), appris sur valve1 0 à 7 :
    # part de chaque capteur dans l'erreur de reconstruction, avant la panne (fausses alertes possibles) et pendant la panne
    _score = autoencodeur()(np.concatenate([e["normal"][:, :, SANS_TEMPERATURES] for e in validation]), "valve1-0-7")
    _avant = np.concatenate([erreur_par_capteur(_score.modele, e["X"][e["fin"] < e["debut_panne"]][:, :, SANS_TEMPERATURES])
                             for e in validation]).mean(axis=0)
    _pendant = np.concatenate([erreur_par_capteur(_score.modele, e["X"][e["y"] == 1][:, :, SANS_TEMPERATURES])
                               for e in validation]).mean(axis=0)
    tp.tableau([{"capteur": CAPTEURS[c], "avant la panne : part de l'erreur": f"{100 * _avant[i] / _avant.sum():.0f} %",
                 "pendant la panne : part de l'erreur": f"{100 * _pendant[i] / _pendant.sum():.0f} %",
                 "pendant / avant": round(float(_pendant[i] / _avant[i]), 1)}
                for i, c in enumerate(SANS_TEMPERATURES)], mo)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pendant la panne, 81 % de l'erreur de reconstruction vient du débit, dont l'erreur est multipliée par 20.6 par rapport à avant la panne. L'erreur des autres capteurs change peu (de 0.9 à 1.4 fois). Avant la panne, la plus grande part vient de la pression (30 %) et des autres capteurs, qui varient sans panne. Le score du TD 3, l'erreur moyenne sur les 6 capteurs, mélange donc le signal de la panne et ce bruit.

    **Essai 5 :**
    Deux changements tests :
    - le **score** : l'erreur du seul débit, au lieu de la moyenne. Le réseau reçoit et reconstruit toujours les 6 capteurs ; seule la note change ;
    - puis le **taux d'apprentissage** (lr) : un pas plus petit peut rendre l'entraînement moins dépendant de son point de départ.
    """)
    return


@app.cell(hide_code=True)
def _(DEBIT, SANS_TEMPERATURES, autoencodeur, mo, sur_5_graines, tp):
    _debit = SANS_TEMPERATURES.index(DEBIT[0])  # position débit sur les 6 capteurs
    essai_leviers = [
        sur_5_graines("lr 2e-3 (TD 3), score moyen", lambda g: autoencodeur(graine=g), SANS_TEMPERATURES),
        *[sur_5_graines(f"lr {nom}, score sur le débit", lambda g, lr=lr: autoencodeur(graine=g, lr=lr, capteur_score=_debit),
                        SANS_TEMPERATURES)
          for nom, lr in (("2e-3 (TD 3)", 2e-3), ("1e-3", 1e-3), ("5e-4", 5e-4), ("2e-4", 2e-4))],
    ]
    tp.tableau(essai_leviers, mo)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Résultat de l'essai 5.**

    - Noter l'erreur du débit divise le coût moyen par plus de deux (de 10.8 à 4.6) : les fausses alertes tombent à 1 à 4, et l'AP monte de 0.916 à 0.945. Mais avec la graine 1, une panne est ratée.
    - Le taux d'apprentissage règle ce défaut (raté). À 1e-3 et à 5e-4, toutes les graines voient les 8 pannes ; à 2e-4, trop petit, deux graines ratent une panne.
    - 5e-4 a le coût moyen le plus bas (2.2 contre 2.4 pour 1e-3), alerte plus tôt (46.0 s contre 50.8 s) et varie le moins d'une graine à l'autre (2 ou 3 fausses alertes).

    **Le modèle retenu : l'autoencodeur, appris avec lr 5e-4, noté sur l'erreur du débit.** L'architecture est celle du TD 3, sans changement ; le modèle final est celui de la graine 0. Face à la référence, il ne fait pas mieux sur le coût (2.2 fausses alertes en moyenne contre 1, un écart non significatif sur 8 expériences), mais il alerte plus tôt (46.0 s contre 55.0 s). Ce choix a été fait parmi plusieurs essais sur les mêmes 8 expériences : seul le test dira si l'avance tient.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Résultats et analyse

    ### 5.1 Réglages figés

    Chaque détecteur apprend le normal sur `valve1` 0 à 7, et son seuil et son n sont choisis sur ces 8 expériences avec les coûts (de la partie 2). Les dernières colonnes montrent le seuil qu'on aurait choisi si une panne ratée coûtait 2, 50 ou 200 au lieu de 10 ; le curseur sous le tableau déplace le seuil des deux détecteurs sur la validation, pour voir ce que le seuil retenu arbitre, sans changer les réglages figés. Rien n'est plus modifié ensuite : le test (`valve1` 8 à 15) est mesuré **une seule fois**, puis la vérification (`valve2`, `other`) avec les mêmes réglages.

    ...
    """)
    return


@app.cell(hide_code=True)
def _(
    DEBIT,
    SANS_TEMPERATURES,
    ap,
    autoencodeur,
    bilan,
    choisir_seuil,
    ecart,
    mo,
    noter,
    tp,
    validation,
):
    retenus = [  # (nom, méthode, capteurs)
        ("Écart du débit (référence)", ecart, DEBIT),
        ("Autoencodeur (lr 5e-4, score sur le débit)",
         autoencodeur(lr=5e-4, capteur_score=SANS_TEMPERATURES.index(DEBIT[0])), SANS_TEMPERATURES),
    ]
    reglages = {}
    scores_validation = {}  # scores détecteurs retenus sur la validation
    _lignes = []
    for _nom, _apprendre, _capteurs in retenus:
        _scores = noter(_apprendre, validation, validation, _capteurs, "valve1-0-7")
        scores_validation[_nom] = _scores
        reglages[_nom] = choisir_seuil(validation, _scores)
        _ligne = {"détecteur": _nom, "seuil": round(reglages[_nom][0], 3), "n": reglages[_nom][1]}
        for _cout in (2, 50, 200):
            _s, _n = choisir_seuil(validation, _scores, _cout)
            _ligne[f"si panne ratée = {_cout}"] = f"{_s:.3f} (n = {_n})"
        _lignes.append(_ligne)


    def mesurer(experiences):

        lignes, details, scores = [], {}, {}
        for nom, apprendre, capteurs in retenus:
            s = noter(apprendre, validation, experiences, capteurs, "valve1-0-7")
            seuil, n = reglages[nom]
            b = bilan(experiences, s, seuil, n)
            lignes.append({"détecteur": nom, "AP": ap(experiences, s),
                           "pannes vues": f"{b['pannes vues']}/{len(experiences)}", "fausses alertes": b["fausses alertes"],
                           "délai moyen (s)": round(b["délai moyen (s)"], 1) if b["délai moyen (s)"] is not None else None,
                           "coût": b["coût"]})
            details[nom], scores[nom] = b["par expérience"], s
        return lignes, details, scores


    def detail(details):
        """Une ligne = une expérience, les détecteurs côte à côte."""
        lignes = []
        for k, e in enumerate(details[retenus[0][0]]):
            ligne = {"expérience": e["expérience"]}
            for nom, _, _ in retenus:
                b = details[nom][k]
                court = nom.split(" (")[0].split(",")[0]
                ligne[f"{court} : délai (s)"] = round(b["délai (s)"], 1) if b["panne vue"] else "ratée"
                ligne[f"{court} : fausses alertes (avant / après la panne)"] = f"{b['avant la panne']} / {b['après la panne']}"
            lignes.append(ligne)
        return lignes


    tp.tableau(_lignes, mo)
    return detail, mesurer, reglages, retenus, scores_validation


@app.cell(hide_code=True)
def _(mo):
    seuil_essaye = mo.ui.slider(0.5, 2.0, step=0.05, value=1.0, show_value=True,
                                label="Seuil essayé, en multiple du seuil retenu")
    seuil_essaye
    return (seuil_essaye,)


@app.cell(hide_code=True)
def _(
    bilan,
    mo,
    reglages,
    retenus,
    scores_validation,
    seuil_essaye,
    tp,
    validation,
):
    # seuil du curseur appliqué à la validation ; (vrais réglages figés (reglages))
    _lignes = []
    for _nom, _, _ in retenus:
        _seuil, _n = reglages[_nom]
        _b = bilan(validation, scores_validation[_nom], _seuil * seuil_essaye.value, _n)
        _lignes.append({"détecteur": _nom, "seuil essayé": round(_seuil * seuil_essaye.value, 3),
                        "pannes vues (validation)": f"{_b['pannes vues']}/8", "fausses alertes (validation)": _b["fausses alertes"],
                        "délai moyen (validation, s)": round(_b["délai moyen (s)"], 1) if _b["délai moyen (s)"] is not None else None,
                        "coût (validation)": _b["coût"]})
    tp.tableau(_lignes, mo)
    return


@app.cell(hide_code=True)
def _(detail, mesurer, mo, np, test, tp):
    # test
    resultats_test, details_test, scores_test = mesurer(test)
    _hasard = round(float(np.concatenate([e["y"] for e in test]).mean()), 3)
    mo.vstack([mo.md(f"### 5.2 Test final : `valve1` 8 à 15\n\nAP d'un détecteur au hasard : {_hasard}"),
               tp.tableau(resultats_test, mo), tp.tableau(detail(details_test), mo)])
    return details_test, scores_test


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.3 Vérification sur d'autres pannes (`valve2` et `other`)

    Les mêmes réglages figés, `valve2` est une autre vanne, le même jour que `valve1` et `other` regroupe d'autres pannes, enregistrées d'autres jours, à d'autres réglages de la pompe (chaque expérience reste calibrée sur ses propres 400 premières secondes).
    """)
    return


@app.cell(hide_code=True)
def _(detail, mesurer, mo, tp, verification):
    _lignes, details_verif = [], {}
    for _famille in ("valve2", "other"):
        _exps = [e for e in verification if e["nom"].startswith(_famille)]
        _res, _det, _ = mesurer(_exps)
        _lignes += [{"famille": _famille, **r} for r in _res]
        details_verif[_famille] = _det
    resultats_verification = _lignes
    mo.vstack([tp.tableau(resultats_verification, mo), mo.md("**Détail `other`**"),
               tp.tableau(detail(details_verif["other"]), mo)])
    return (details_verif,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.4 Le capteur qui explique l'alerte

    Pour chaque panne vue par l'autoencodeur, on prend la fenêtre de la première alerte et on regarde quel capteur est le plus mal reconstruit (coôté métier ce serait le capteur à montrer au technicien).
    """)
    return


@app.cell(hide_code=True)
def _(
    CAPTEURS,
    details_test,
    details_verif,
    erreur_par_capteur,
    mo,
    np,
    retenus,
    test,
    tp,
    validation,
    verification,
):
    _nom, _apprendre, _capteurs = retenus[1]
    _modele = _apprendre(np.concatenate([e["normal"][:, :, _capteurs] for e in validation]), "valve1-0-7").modele
    _noms = [CAPTEURS[c] for c in _capteurs]
    _lignes = []
    for _exps, _details in ((test, details_test[_nom]), *[(
            [e for e in verification if e["nom"].startswith(f)], details_verif[f][_nom]) for f in ("valve2", "other")]):
        for _e, _b in zip(_exps, _details):
            if not _b["panne vue"]:
                continue
            _erreur = erreur_par_capteur(_modele, _e["X"][[_b["fenêtre d'alerte"]]][:, :, _capteurs])[0]
            _part = _erreur / _erreur.sum()
            _lignes.append({"expérience": _e["nom"], "capteur le plus mal reconstruit": _noms[int(_part.argmax())],
                            "part de l'erreur": f"{100 * _part.max():.0f} %"})
    tp.tableau(_lignes, mo)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.5 Expérience de test vue par les deux détecteurs

    En haut, le débit ; en bas, les scores des deux détecteurs, divisés par leur seuil (au-dessus de 1, la fenêtre dépasse le seuil). La zone grisée est la panne ; un trait vertical marque la première alerte pendant la panne. Par défaut, l'expérience affichée est celle où la référence réagit le plus tard ; le menu permet d'en afficher une autre.
    """)
    return


@app.cell(hide_code=True)
def _(details_test, mo, retenus, test):
    # par défaut : l'expérience de test où la référence réagit le plus tard
    _ref = retenus[0][0]
    _plus_tard = max(range(len(test)), key=lambda i: 1e9 if details_test[_ref][i]["délai (s)"] is None else details_test[_ref][i]["délai (s)"])
    experience_affichee = mo.ui.dropdown(options={e["nom"]: k for k, e in enumerate(test)}, value=test[_plus_tard]["nom"],
                                         label="Expérience de test affichée")
    experience_affichee
    return (experience_affichee,)


@app.cell(hide_code=True)
def _(
    details_test,
    experience_affichee,
    plt,
    reglages,
    retenus,
    scores_test,
    skab,
    test,
):
    _k = experience_affichee.value
    _e = test[_k]
    _fig, (_h, _b) = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True)
    _h.plot(skab["valve1"][8 + _k]["Volume Flow RateRMS"].to_numpy(), color="tab:blue", lw=0.8)
    _h.set_ylabel("débit")
    for _ax in (_h, _b):
        _ax.axvspan(_e["debut_panne"], _e["fin_panne"], color="gray", alpha=0.25)
    for _nom, _, _ in retenus:
        _seuil, _ = reglages[_nom]
        _l, = _b.plot(_e["fin"], scores_test[_nom][_k] / _seuil, lw=1, label=_nom)
        _f = details_test[_nom][_k]["fenêtre d'alerte"]
        if _f is not None:
            _b.axvline(_e["fin"][_f], color=_l.get_color(), ls="--")
    _b.axhline(1, color="black", lw=0.6)
    _b.set_ylabel("score / seuil")
    _b.set_xlabel(f"ligne (seconde) de {_e['nom']}")
    _b.legend(fontsize=8)
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.6 Analyse

    Sur le test, les deux détecteurs voient les 8 pannes sans aucune fausse alerte. L'autoencodeur prévient un peu plus tôt (40.8 s contre 46.0 s en moyenne), et c'est le cas dans les 8 expériences. Sur ces pannes de vanne, son score suit presque celui de la référence : les deux surveillent surtout le débit.

    Les autres pannes : `valve2` donne le même résultat que le test (ce qui est attendu) : même jour = même type de panne. Sur `other`, les deux voient 12 pannes sur 13 avec 8 fausses alertes, mais l'autoencodeur prévient bien plus tôt (20.7s contre 75.3 s). L'écart vient de `other/5` à `other/9`, des pannes qui commencent par les vibrations et non par le débit.

    Pour chaque alerte, l'autoencodeur indique le capteur le plus mal reconstruit : le débit pour les vannes, un accéléromètre pour `other/5` à `9`. La référence ne peut pas le faire, puisqu'elle ne regarde que le débit.

    **Les limites**
    `other/13` est ratée par les deux détecteurs : la pompe y tournait à un autre réglage (débit de 81 au démarrage contre environ 127 les autres jours). Les fausses alertes de `other` viennent aussi de réglages différents de ceux de `valve1` : il faudrait recalculer le seuil pour chaque régime de pompe.

    Ces résultats reposent sur peu d'expériences (8 pour régler, 8 pour tester), toutes du même jour. Ils supposent aussi 400 secondes de fonctionnement normal après chaque démarrage, et la taille des fenêtres (32 s) n'a pas été réglée.

    ---

    Le seuil est celui qui coûte le moins sur la validation, avec une panne ratée à 10 et une fausse alerte à 1. Il reste le même de 2 à 200, car sur la validation un même seuil voit toutes les pannes sans fausse alerte. Le curseur montre le compromis : plus bas, on alerte plus tôt mais avec des fausses alertes ; plus haut, on rate des pannes.


    **Conclusion**
    Sur les pannes de vanne, une règle simple sur le débit suffit. L'autoencodeur apporte surtout de l'avance et une explication sur les pannes d'un autre type.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Fiche de décision

    | Rubrique | Votre réponse |
    |---|---|
    | Problème métier | Prévenir une panne de pompe à temps, sans déplacer le technicien pour rien |
    | Baseline classique et son score | Écart du débit au démarrage. Test : 8/8 pannes, 0 fausse alerte, 46.0 s |
    | Modèle retenu et pourquoi | Autoencodeur (du TD 3 lr 5e-4, score sur le débit) : voit toutes les pannes avec toutes les graines, et indique le capteur en cause |
    | Métrique principale et score obtenu | Coût (panne ratée 10, fausse alerte 1), puis délai. Test : coût 0, 40.8 s contre 46.0 s |
    | Seuil ou réglage retenu, justification métier | Seuil de coût minimal sur la validation, identique de 2 à 200 |
    | Coût (annotation, entraînement, inférence, matériel) | Aucune annotation, 1.5 s d'entraînement, < 0.3 ms par fenêtre, un ordinateur MBP M5 Pro mps |
    | Principaux cas d'échec | `other/13` ratée ; 8 fausses alertes sur `other` (autres réglages) ; 400 s normales requises après démarrage |
    | Le deep learning est-il justifié ici ? | Peu sur les vannes ; oui sur les autres pannes : 20.7 s contre 75.3 s, et le capteur en cause |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Je ne dirais pas oui, il faut le tester sur bien plus d'expériences + recalculer le seuil par régime de pompe et en tester sur des pannes réelles pour pouvoir décider, voire essayer d'autres solutions mai pour ce cadre on peut dire que c'est assez prometteur |
    """)
    return


if __name__ == "__main__":
    app.run()
