"""Image classification and the 15-example crazing experiment."""

import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog, local_binary_pattern
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torchvision import transforms

from outils import tp_utils as tp

RARE = tp.NEU_CLASSES.index("crazing")


def texture(image):
    gray = image.convert("L")
    codes = local_binary_pattern(np.asarray(gray), 8, 1, method="uniform")
    histogram = np.histogram(codes, bins=10, range=(0, 10))[0]
    edges = hog(np.asarray(gray.resize((128, 128))) / 255, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2))
    return np.concatenate([edges, histogram / histogram.sum()])


def features(images, network):
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(tp.MOYENNE, tp.ECART),
    ])
    dataset = [(transform(image), 0) for image in images]
    return {"svm": np.stack([texture(image) for image in images]),
            "efficientnet": tp.extraire_embeddings(network, dataset)}


def cost(labels, predictions):
    # Missing a crack requires a costly reinspection. Other confusions cost one unit.
    return int(np.where(labels == RARE, 10, 1)[labels != predictions].sum())


def predict(scores, offset):
    adjusted = scores.copy()
    adjusted[:, RARE] += offset
    return adjusted.argmax(axis=1)


def fit(method, x, y, validation, targets, balanced):
    weight = "balanced" if balanced else None
    candidates = []
    for c in (0.1, 1, 10, 100):
        classifier = (SVC(C=c, class_weight=weight) if method == "svm" else
                      LogisticRegression(C=c, class_weight=weight, max_iter=3000))
        model = make_pipeline(StandardScaler(), classifier).fit(x, y)
        scores = model.decision_function(validation)
        for offset in (0, 0.25, 0.5, 1, 2, 4):
            loss = cost(targets, predict(scores, offset))
            candidates.append((loss, offset, c, model))
    return min(candidates, key=lambda row: row[:3])


def run():
    train, labels, val, targets, test, truth, names = tp.charger_neu(180, 100, 0, 20)
    labels, targets, truth = map(np.asarray, (labels, targets, truth))
    if not np.all(np.bincount(labels, minlength=6) == 180):
        raise ValueError("Expected 180 training images per class. Check NEU-DET.")
    network = nn.Sequential(tp.charger_modele("efficientnet_b0").features[:6],
                            nn.AdaptiveAvgPool2d(1), nn.Flatten())
    images = [Image.open(path).convert("RGB") for path in train]
    training = features(images, network)
    validation = features([Image.open(path).convert("RGB") for path in val], network)

    selected = np.random.default_rng(0).choice(np.flatnonzero(labels == RARE), 15, replace=False)
    keep = labels != RARE
    keep[selected] = True
    # Only the 15 retained training images are reflected.
    extra = features([flip(images[i]) for i in selected for flip in
                      (ImageOps.flip, ImageOps.mirror, lambda im: im.rotate(180))], network)
    models = {}
    for method, matrix in training.items():
        for scenario in ("full", "rare", "balanced", "flips"):
            x, y = (matrix, labels) if scenario == "full" else (matrix[keep], labels[keep])
            if scenario == "flips":
                x = np.vstack([x, extra[method]])
                y = np.append(y, np.full(len(extra[method]), RARE))
            models[method, scenario] = fit(method, x, y, validation[method], targets,
                                           scenario == "balanced")

    # Freeze all choices before evaluating the held-out images.
    held_out = features([Image.open(path).convert("RGB") for path in test], network)
    results = {}
    for (method, scenario), (loss, offset, c, model) in models.items():
        predictions = predict(model.decision_function(held_out[method]), offset)
        results[f"{method}_{scenario}"] = {
            "C": c, "offset": offset, "validation_cost": loss, "cost": cost(truth, predictions),
            "confusion": confusion_matrix(truth, predictions).tolist(),
            "metrics": classification_report(truth, predictions, target_names=names,
                                             output_dict=True, zero_division=0),
        }
    return {"rare_images": [train[i].name for i in selected], "results": results}
