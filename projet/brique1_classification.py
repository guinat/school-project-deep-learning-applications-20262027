import marimo

__generated_with = "0.25.1"
app = marimo.App(
    width="medium",
    app_title="Usine 4.0 - Brique 1 : Classification",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from skimage.feature import local_binary_pattern
    from skimage.feature import hog
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    # Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    return (
        SVC,
        StandardScaler,
        hog,
        local_binary_pattern,
        make_pipeline,
        mo,
        np,
        torch,
        tp,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet Usine 4.0 — Brique 1 : Classification

    **Groupe :** ... · **Membres :** Elyes DOS SANTOS, Nathan GUIHOT, Faikidine AHMED, Arno GUILLARME, Clement OTERO

    **Mode d'emploi de ce modèle**

    - Copiez ce fichier dans `projet/` (par exemple sous le nom indiqué à la fin du TD,
      `brique1_classification.py` ; le sujet est dans `projet/SUJET.md`),
      puis ouvrez la copie : `marimo edit projet/brique1_classification.py`.
    - Les fonctions fournies restent accessibles par `tp.` (chargement des données, affichage, cache).
      Les fonctions que vous avez écrites dans un TD ne s'importent pas d'un notebook à l'autre : copiez dans
      une cellule de cette brique celles dont vous avez besoin.
    - Dans une cellule, une variable dont le nom commence par un tiret bas reste locale à la cellule.
    - Fixez les graines (`tp.fixer_graine(0)`) et gardez les résultats des calculs longs
      (`tp.sauver_cache`, `tp.charger_cache`) pour ne pas les relancer à chaque ouverture.
    - Ne réglez rien sur le jeu de test : gardez une partie des données pour la validation, et ne mesurez sur
      le test qu'une fois vos choix faits.
    - Remplacez les `...` par votre travail et supprimez ce mode d'emploi avant le rendu.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. La question et les données

    Quelle question métier cette brique traite-t-elle ?

    On veut reconnaître automatiquement le type de défaut présent sur une tôle, parmi 6 types.

    Quelles données, en quelle quantité, comment sont-elles découpées (entraînement, validation, test) ?

    On utilise 900 images de NEU-DET : 180 pour l'entraînement, 120 pour la validation et 600 pour le test, avec autant d'images par type.
    """)
    return


@app.cell
def _(tp):
    # Chargement et découpage des données. Exemple pour les images NEU (voir outils/tp_utils.py) :
    # (images_train, y_train, images_val, y_val, images_test, y_test,
    #  noms) = tp.charger_neu(n_train_par_classe=30, n_val_par_classe=20, n_test_par_classe=100)
    dossier_donnees = tp.DONNEES
    (images_train, y_train, images_val, y_val, images_test, y_test, noms) = tp.charger_neu(n_train_par_classe=30, n_val_par_classe=20, n_test_par_classe=100)
    return images_test, images_train, images_val, noms, y_test, y_train, y_val


@app.cell
def _(images_test, images_train, images_val, noms, np, tp, y_train):
    # Visualisation des données et des types de défauts (1 ex par type de défaut)
    _ds = tp.DatasetImages(images_train, y_train, transform=lambda x: x)
    _idx = [y_train.index(c) for c in range(6)]   

    print(len(images_train), len(images_val), len(images_test)) # tailles des 
    print(np.bincount(y_train))
    print(_ds.image_brute(0).size, _ds.image_brute(0).mode)
 
    tp.grille([_ds.image_brute(i) for i in _idx],
              [noms[y_train[i]] for i in _idx], n_col=3, taille=2.5)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. La baseline classique

    Une méthode sans réseau de neurones, raisonnable pour ce problème : laquelle, pourquoi, quel score ?

    On utilise HOG + LBP + SVM, car les défauts se distinguent par leurs contours et leur texture, et on obtient 87,2 % sur le test.
    """)
    return


@app.cell
def _(local_binary_pattern, np):
    # LBP pour détecter les détails fins : transforme une image en 10 nombres qui décrivent sa texture
    def descripteur_lbp(img):
        img = img.convert("L")
        ar = np.asarray(img)

        # Compare chaque pixel à ses 8 voisins (rayon 1) ; "uniform" ne laisse que 10 codes possibles
        codes = local_binary_pattern(ar, 8, 1, method= "uniform")

        hist, _ = np.histogram(codes, bins= 10, range= (0, 10))
        # On divise par le total pour avoir des proportions (somme = 1)
        hist = hist / hist.sum()

        return hist

    return (descripteur_lbp,)


@app.cell
def _(descripteur_lbp, images_train, tp, y_train):
    # Vérification dimensions des effectifs du LBP
    _img = tp.DatasetImages(images_train, y_train, transform=lambda x: x).image_brute(0)
    _v = descripteur_lbp(_img)         
    print(_v.shape, _v.sum())
    return


@app.cell
def _(descripteur_lbp, hog, np):
    # Association du HOG et du LBP pour détecter contours et détails fin
    def descripteur_hog_lbp(img):
        img_lbp = descripteur_lbp(img) # pour les détails fins on veut la plus haute résolution
        img = img.convert("L").resize((128,128)) # on resize l'image pour le HOG pour travailler avec de plus petits vecteurs
        array = np.asarray(img) / 255.0
        # HOG : compte les directions des contours (9 directions) dans des cellules de 16x16 pixels
        img_hog = hog(array, orientations= 9, pixels_per_cell= (16,16), cells_per_block= (2,2))

        # Met les deux vecteurs bout à bout
        return np.concatenate([img_hog, img_lbp])

    return (descripteur_hog_lbp,)


@app.cell
def _(descripteur_hog_lbp, images_train, tp, y_train):
    # Vérification dimensions HOG + LBP
    _img = tp.DatasetImages(images_train, y_train, transform=lambda x: x).image_brute(0)
    _v = descripteur_hog_lbp(_img)
    print(_v.shape)
    return


@app.cell
def _(descripteur_hog_lbp, images_train, images_val, np, tp, y_train, y_val):
    # Calcule les vecteurs HOG + LBP de toutes les images d'entraînement et de validation
    _ds_train = tp.DatasetImages(images_train, y_train, transform=lambda x: x)
    _ds_val = tp.DatasetImages(images_val, y_val, transform=lambda x: x)

    # np.stack empile les vecteurs : une ligne par image
    train_hl = np.stack([descripteur_hog_lbp(_ds_train.image_brute(i)) for i in range(len(_ds_train))])
    val_hl = np.stack([descripteur_hog_lbp(_ds_val.image_brute(i)) for i in range(len(_ds_val))])
    return train_hl, val_hl


@app.cell
def _(train_hl, val_hl):
    # Verification dimensions de train_hl et val_hl
    print(train_hl.shape, val_hl.shape)
    return


@app.cell
def _(
    SVC,
    StandardScaler,
    make_pipeline,
    np,
    train_hl,
    val_hl,
    y_train,
    y_val,
):
    # Entraîne un SVM avec une valeur de C et renvoie son accuracy de validation et le modèle
    def classifieur_svm(c):
        # StandardScaler met les valeurs à la même échelle ; C règle la tolérance aux erreurs ; "rbf" permet une frontière courbe
        svm = make_pipeline(StandardScaler(), SVC(C=c, kernel="rbf")).fit(train_hl, y_train)
        # La moyenne des True/False donne la part de bonnes réponses
        svm_acc = float(np.mean(svm.predict(val_hl) == np.asarray(y_val)))
        return svm_acc, svm

    return (classifieur_svm,)


@app.cell
def _(classifieur_svm):
    # Déterminer la meilleure valeur de c pour avoir la meilleure accuracy sur validation
    _essais = {c: classifieur_svm(c) for c in (1, 10, 100)}
    for _c, (_acc, _) in _essais.items():
        print(_c, _acc)

    # En cas d'égalité, max() garde le premier, donc le plus petit C
    _meilleur_c = max(_essais, key=lambda c: _essais[c][0])
    svm_baseline = _essais[_meilleur_c][1]
    # à accuracy égale on décide de garder c=10 car 10<100 ainsi le modèle sera moins exposé au surapprentissage
    return (svm_baseline,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. L'approche par deep learning

    Quel modèle, quelle stratégie d'adaptation, quels réglages essayés (comparés sur la validation) ?

    On garde EfficientNet-B0 gelé (features[:6]) avec une régression logistique, car il fait 100 % sur la validation, contre 98,3 % avec toutes les features et au mieux 96,7 % avec le fine-tuning.
    """)
    return


@app.cell
def _(images_train, images_val, tp, y_train, y_val):
    # Imports et jeux de données
    import torch.nn as nn
    from sklearn.linear_model import LogisticRegression
    from torchvision import transforms as T

    # Même normalisation des couleurs que pour le pré-entraînement sur ImageNet
    _norm = T.Normalize(tp.MOYENNE, tp.ECART)
    transfo_eval = T.Compose([T.Resize((224, 224)), T.ToTensor(), _norm])
    # Une tôle retournée reste une tôle : retournements horizontaux et verticaux
    transfo_aug = T.Compose([T.Resize((224, 224)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ToTensor(), _norm])

    ds_train_eval = tp.DatasetImages(images_train, y_train, transfo_eval)
    ds_train_aug = tp.DatasetImages(images_train, y_train, transfo_aug)
    ds_val = tp.DatasetImages(images_val, y_val, transfo_eval)
    return (
        LogisticRegression,
        ds_train_aug,
        ds_train_eval,
        ds_val,
        nn,
        transfo_eval,
    )


@app.cell
def _(
    LogisticRegression,
    StandardScaler,
    ds_train_eval,
    ds_val,
    make_pipeline,
    nn,
    np,
    tp,
    y_train,
    y_val,
):
    # Transforme les images en vecteurs avec le réseau gelé, puis entraîne une régression logistique dessus
    def evaluer_lineaire(extracteur):
        tp.fixer_graine(0)
        # Embedding : le vecteur de nombres que le réseau produit pour chaque image
        emb_tr = tp.extraire_embeddings(extracteur, ds_train_eval)
        emb_va = tp.extraire_embeddings(extracteur, ds_val)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(emb_tr, y_train)
        acc = float(np.mean(clf.predict(emb_va) == np.asarray(y_val)))
        # Petite fonction gardée pour plus tard, pour prédire sur d'autres images
        predire = lambda ds: clf.predict(tp.extraire_embeddings(extracteur, ds))
        return {"acc": acc, "predire": predire}

    # Features basses (112 valeurs)
    _m = tp.charger_modele("efficientnet_b0")
    # features[:6] garde les 6 premiers blocs ; AdaptiveAvgPool2d(1) fait la moyenne de chaque carte
    _bas = nn.Sequential(_m.features[:6], nn.AdaptiveAvgPool2d(1), nn.Flatten())
    # Features complètes (1280 valeurs)
    _complet = tp.charger_modele("efficientnet_b0")
    # nn.Identity() ne fait rien : on enlève la dernière couche pour récupérer le vecteur de 1280 valeurs
    _complet.classifier = nn.Identity()

    resultats_lineaires = {
        "linéaire sur features[:6]" : evaluer_lineaire(_bas),
        "linéaire sur features complètes" : evaluer_lineaire(_complet)
    }

    for _nom, _r in resultats_lineaires.items():
        print(_nom, _r["acc"])
    return (resultats_lineaires,)


@app.cell
def _(ds_train_aug, nn, noms, torch, tp):
    # EfficientNet-B0 à 6 classes, gelé sauf la tête et les n derniers étages
    def construire_modele(n_etages):
        modele = tp.charger_modele("efficientnet_b0")
        # Dropout éteint 20 % des valeurs au hasard à l'entraînement contre le surapprentissage
        modele.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, len(noms)))
        for p in modele.parameters():
            # False = poids gelé, il ne change pas pendant l'entraînement
            p.requires_grad = False
        if n_etages > 0: 
            # [-n_etages:] prend les n derniers étages
            for p in modele.features[-n_etages:].parameters():
                p.requires_grad = True
        for p in modele.classifier.parameters():
            p.requires_grad = True
        return modele

    # Entraîne le modèle et renvoie la dernière époque
    def entrainer(n_etages, epoques=5, lr_tete=3e-3, lr_backbone=3e-4):
        tp.fixer_graine(0)
        dev = tp.appareil()
        modele = construire_modele(n_etages).to(dev)

        # Le learning rate est plus faible sur les poids pré-entraînés
        groupes = [{"params": list(modele.classifier.parameters()), "lr": lr_tete}]
        params_backbone = [p for p in modele.features.parameters() if p.requires_grad]
        if params_backbone:
            groupes.append({"params": params_backbone, "lr": lr_backbone})
        # AdamW ajuste les poids ; weight_decay les empêche de devenir trop grands
        optimiseur = torch.optim.AdamW(groupes, weight_decay=1e-4)
        # label_smoothing évite que le modèle soit trop sûr de lui
        critere = nn.CrossEntropyLoss(label_smoothing=0.1)
        chargeur = torch.utils.data.DataLoader(ds_train_aug, batch_size=32, shuffle=True)

        for _ in range(epoques):
            modele.train()
            for x, y in chargeur:
                # Remet les gradients à zéro, sinon ils s'additionnent d'un lot à l'autre
                optimiseur.zero_grad()
                # Calcule l'erreur, puis backward() calcule les gradients
                critere(modele(x.to(dev)), y.to(dev)).backward()
                optimiseur.step()
        # eval() passe en mode prédiction (dropout désactivé)
        return modele.eval()

    return construire_modele, entrainer


@app.cell
def _(
    construire_modele,
    ds_val,
    entrainer,
    mo,
    np,
    resultats_lineaires,
    torch,
    tp,
    y_val,
):
    # Sauvegarde des poids
    _dossier = mo.notebook_dir() / "poids"
    _dossier.mkdir(exist_ok=True)

    # Cherche et charge les poids s'ils existent. Entraine le modele et sauvegarde les poids sinon
    def _evaluer_finetune(n_etages):
        chemin = _dossier / f"brique1_ft{n_etages}.pt"
        if chemin.exists():
            modele = construire_modele(n_etages)
            # map_location="cpu" permet de charger les poids même sans carte graphique
            modele.load_state_dict(torch.load(chemin, map_location="cpu"))
        else:
            modele = entrainer(n_etages)
            torch.save(modele.state_dict(), chemin)
        # tp.predire renvoie (classes, probabilités) : [0] garde les classes
        predire = lambda ds: tp.predire(modele, ds)[0]
        acc = float(np.mean(predire(ds_val) == np.asarray(y_val)))
        return {"acc": acc, "predire": predire}


    # Ordre du plus simple au plus complexe : à égalité, max() garde le plus simple
    resultats_dl = dict(resultats_lineaires)
    for _n in (0, 1, 2):
        resultats_dl[f"fine-tuning, {_n} étage(s) dégelé(s)"] = _evaluer_finetune(_n)

    nom_retenu = max(resultats_dl, key=lambda nom: resultats_dl[nom]["acc"])
    tp.tableau([{"méthode": n, "accuracy validation": round(r["acc"], 3)} for n, r in resultats_dl.items()], mo)
    return nom_retenu, resultats_dl


@app.cell
def _(
    LogisticRegression,
    SVC,
    StandardScaler,
    descripteur_hog_lbp,
    ds_val,
    make_pipeline,
    nn,
    np,
    tp,
    transfo_eval,
    val_hl,
    y_val,
):
    # Accuracy de validation avec 10, 30 puis 100 images d'entraînement par type
    _m = tp.charger_modele("efficientnet_b0")
    _extracteur = nn.Sequential(_m.features[:6], nn.AdaptiveAvgPool2d(1), nn.Flatten())
    _emb_val = tp.extraire_embeddings(_extracteur, ds_val)

    for _n in (10, 30, 100):
        # *_ ignore les autres valeurs renvoyées (validation et test)
        _imgs, _y, *_ = tp.charger_neu(n_train_par_classe=_n, n_val_par_classe=20, n_test_par_classe=100)

        # Baseline : SVM, en gardant le meilleur C
        _brut = tp.DatasetImages(_imgs, _y, transform=None)
        _x = np.stack([descripteur_hog_lbp(_brut.image_brute(i)) for i in range(len(_brut))])
        _meilleur_svm = 0
        for _c in (1, 10, 100):
            _svm = make_pipeline(StandardScaler(), SVC(C=_c)).fit(_x, _y)
            _meilleur_svm = max(_meilleur_svm, np.mean(_svm.predict(val_hl) == np.asarray(y_val)))

        # Deep learning : régression logistique sur features[:6]
        _emb = tp.extraire_embeddings(_extracteur, tp.DatasetImages(_imgs, _y, transfo_eval))
        _clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(_emb, _y)
        _acc_deep = np.mean(_clf.predict(_emb_val) == np.asarray(y_val))

        print(f"{_n} images : SVM {_meilleur_svm:.3f} | deep {_acc_deep:.3f}")
    return


@app.cell
def _(
    descripteur_hog_lbp,
    images_test,
    nom_retenu,
    np,
    resultats_dl,
    svm_baseline,
    tp,
    transfo_eval,
    y_test,
):
    # Mesure finale. Mêmes images de test pour DL et Baseline
    _brut = tp.DatasetImages(images_test, y_test, transform=lambda x: x)
    _x_test = np.stack([descripteur_hog_lbp(_brut.image_brute(i)) for i in range(len(_brut))])
    score_baseline = float(np.mean(svm_baseline.predict(_x_test) == np.asarray(y_test)))

    _ds_test = tp.DatasetImages(images_test, y_test, transfo_eval)
    pred_test = resultats_dl[nom_retenu]["predire"](_ds_test)
    score_modele = float(np.mean(pred_test == np.asarray(y_test)))

    print(f"{nom_retenu} | baseline {score_baseline:.3f} | deep {score_modele:.3f} | {len(y_test)} images")
    return pred_test, score_baseline, score_modele


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Résultats et analyse

    Tableau comparatif (mêmes données, même métrique pour toutes les méthodes), cas d'échec, seuil ou réglage
    retenu et sa justification en termes de coût métier.

    Le deep learning fait 4 erreurs sur 600 contre 77 pour la baseline, et on n'a pas de seuil car on suppose que toutes les erreurs coûtent pareil.
    """)
    return


@app.cell
def _(mo, score_baseline, score_modele, tp):
    # Une ligne par méthode, la même métrique pour toutes ; ajoutez ensuite vos figures et vos cas d'échec.
    tableau_final = [
        {"méthode": "baseline classique", "score sur le test": score_baseline},
        {"méthode": "deep learning", "score sur le test": score_modele},
    ]
    tp.tableau(tableau_final, mo)
    return


@app.cell
def _(images_test, mo, noms, np, pred_test, tp, y_test):
    # Matrice de confusion et images mal classées par le modèle retenu
    _matrice, _fig = tp.matrice_confusion(y_test, pred_test, noms, taille=5)

    # np.flatnonzero donne les positions des images mal classées
    _erreurs = np.flatnonzero(pred_test != np.asarray(y_test))
    _ds = tp.DatasetImages(images_test, y_test, transform=None)
    _titres = [f"réel {noms[y_test[i]]}\nprédit {noms[pred_test[i]]}" for i in _erreurs]

    mo.vstack([_fig, tp.grille([_ds.image_brute(i) for i in _erreurs], _titres, n_col=4, taille=2.5)])
    return


@app.cell
def _(
    LogisticRegression,
    StandardScaler,
    ds_train_eval,
    images_test,
    nn,
    noms,
    np,
    pred_test,
    torch,
    tp,
    transfo_eval,
    y_test,
    y_train,
):
    # Grad-CAM sur les erreurs
    _m = tp.charger_modele("efficientnet_b0")
    _cartes = _m.features[:6]
    _extracteur = nn.Sequential(_cartes, nn.AdaptiveAvgPool2d(1), nn.Flatten())

    _emb = tp.extraire_embeddings(_extracteur, ds_train_eval)
    _cartes.cpu()  #extraire_embeddings a mis le modèle sur la puce graphique ; on le remet sur le processeur
    _scaler = StandardScaler().fit(_emb)
    _logreg = LogisticRegression(max_iter=3000).fit(_scaler.transform(_emb), y_train)

    _ds = tp.DatasetImages(images_test, y_test, transfo_eval)
    _imgs, _titres = [], []
    for _i in np.flatnonzero(pred_test != np.asarray(y_test)):
        _x, _ = _ds[_i]
        # no_grad : pas besoin de gradients ici ; _x[None] ajoute la dimension du lot (1 image)
        with torch.no_grad():
            _a = _cartes(_x[None])[0] 
        for _nom, _c in (("prédit", pred_test[_i]), ("réel", y_test[_i])):
            # Poids de chaque carte pour la classe ; on divise par scale_ pour annuler la mise à l'échelle
            _poids = torch.tensor(_logreg.coef_[_c] / _scaler.scale_, dtype=torch.float32)
            # Somme pondérée des cartes ; relu garde seulement ce qui va dans le sens de la classe
            _carte = torch.relu((_poids[:, None, None] * _a).sum(0))
            # Ramène la carte entre 0 et 1 (1e-8 évite une division par zéro)
            _carte = (_carte - _carte.min()) / (_carte.max() - _carte.min() + 1e-8)
            _imgs.append(tp.superposer(tp.denormaliser(_x), _carte.numpy()))
            _titres.append(f"{_nom} : {noms[_c]}")

    tp.grille(_imgs, _titres, n_col=4, taille=2.5)
    return


@app.cell
def _(
    LogisticRegression,
    StandardScaler,
    ds_train_eval,
    images_test,
    make_pipeline,
    nn,
    tp,
    transfo_eval,
    y_test,
    y_train,
):
    # Temps d'entraînement et d'inférence
    _m = tp.charger_modele("efficientnet_b0")
    _extracteur = nn.Sequential(_m.features[:6], nn.AdaptiveAvgPool2d(1), nn.Flatten())

    with tp.Chrono() as _c:
        _emb = tp.extraire_embeddings(_extracteur, ds_train_eval)
        _clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(_emb, y_train)
    print(f"entraînement : {_c.secondes:.1f} s")

    _ds = tp.DatasetImages(images_test, y_test, transfo_eval)
    with tp.Chrono() as _c:
        _clf.predict(tp.extraire_embeddings(_extracteur, _ds))
    print(f"inférence : {_c.secondes / len(_ds) * 1000:.1f} ms par image, sur {tp.appareil()}")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Fiche de décision

    | Rubrique | Votre réponse |
    |---|---|
    | Problème métier | Reconnaître le type d'un défaut de surface sur une tôle, parmi 6 types |
    | Baseline classique et son score | HOG + LBP + SVM (C = 10) : 87,2 % sur le test (600 images) |
    | Modèle retenu et pourquoi | EfficientNet-B0 gelé (features[:6]) + régression logistique : meilleur score de validation, le plus léger, et le fine-tuning n'apporte rien |
    | Métrique principale et score obtenu | Accuracy car classes équilibrées. 99,3 % sur le test, intervalle à 95 % d'environ 98,3 à 99,7 % |
    | Seuil ou réglage retenu, justification métier | Pas de seuil : on prend la classe la plus probable, en supposant que toutes les confusions entre types coûtent pareil |
    | Coût (annotation, entraînement, inférence, matériel) | 180 images annotées (30 par type) ; entraînement 2,5 s ; inférence 14,8 ms par image ; CPU seul |
    | Principaux cas d'échec | 4 erreurs sur 600, toutes prédites « inclusion » : 3 rayures et 1 pitted_surface |
    | Le deep learning est-il justifié ici ? | Oui : 4 erreurs contre 77 pour la baseline, et avec 10 images par type il fait déjà mieux qu'elle avec 100 (sur la validation) |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Non, sous conditions : il y a aucune tôle saine dans les données, pas de localisation du défaut, pas de test avec du flou, mauvais éclairage ou du bruit sur les images de la ligne |
    """)
    return


if __name__ == "__main__":
    app.run()
