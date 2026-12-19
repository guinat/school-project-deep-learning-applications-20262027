"""Localize steel defects using the settings studied in brique2."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou

from outils import tp_utils as tp


def baseline(path):
    # Local contrast and closing parameters selected on validation in brique2.
    gray = cv2.cvtColor(tp.lire_image_rgb(path), cv2.COLOR_RGB2GRAY).astype(np.float32)
    contrast = abs(cv2.GaussianBlur(gray, (0, 0), 2) - cv2.GaussianBlur(gray, (0, 0), 10))
    mask = (contrast > contrast.mean() + 1.5 * contrast.std()).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    stats = cv2.connectedComponentsWithStats(mask)[2]
    return np.array([[x, y, x + w, y + h] for x, y, w, h, area in stats[1:] if area >= 400],
                    dtype=np.float32).reshape(-1, 4)


def measure(predictions, annotations, threshold, typed=False):
    found = total = proposed = localized = 0
    hits = np.zeros(6, dtype=int)
    counts = np.zeros(6, dtype=int)
    for (boxes, scores, types), (truth, labels) in zip(predictions, annotations, strict=True):
        keep = scores >= threshold
        overlaps = box_iou(torch.from_numpy(boxes[keep]), torch.from_numpy(truth)).numpy()
        if typed:
            overlaps[types[keep, None] != labels] = 0
        # YOLO predictions are ordered by confidence. Each target is matched once.
        matched = np.zeros(len(labels), dtype=bool)
        for row in overlaps:
            row[matched] = 0
            if row.size and row.max() >= 0.3:
                matched[row.argmax()] = True
        hits += np.bincount(labels[matched], minlength=6)
        counts += np.bincount(labels, minlength=6)
        found += int(matched.sum())
        localized += int(matched.any())
        total += len(labels)
        proposed += len(overlaps)
    missed, false = total - found, proposed - found
    recalls = {name: int(h) / int(n) for name, h, n in zip(tp.NEU_CLASSES, hits, counts) if n}
    return {"missed": missed, "false": false, "cost": 10 * missed + false,
            "precision": found / max(1, proposed), "recall": found / total,
            "localized_images": localized, "recall_by_type": recalls}


def infer(model, images):
    predictions = []
    for start in range(0, len(images), 32):
        predictions.extend(tp.predictions_yolo(model, images[start:start + 32],
                                               taille=320, agnostique=True))
    return predictions


def run():
    weights = Path(__file__).parent / "poids/brique2_yolov8n_320.pt"
    with TemporaryDirectory() as directory:
        root = Path(directory)
        config = tp.voc_vers_yolo(tp.DONNEES / "NEU", root, tp.NEU_CLASSES,
                                  parties=tp.decoupage_neu())
        val, test = (tp.lister_images(root, split) for split in ("val", "test"))
        if (len(val), len(test), len(tp.lister_images(root, "train"))) != (120, 600, 1080):
            raise ValueError("Incomplete NEU-DET images or XML annotations.")
        if not weights.exists():
            model = tp.charger_yolo("yolov8n.pt")
            model.train(data=str(config), epochs=30, imgsz=320, batch=16, workers=0,
                        amp=False, seed=0, deterministic=True, project=str(tp.SORTIES))
            shutil.copy(model.trainer.save_dir / "weights/best.pt", weights)
        model = tp.charger_yolo(str(weights.resolve()))
        annotations = [tp.lire_annotations(path) for path in val]
        predictions = infer(model, val)
        loss, threshold = min((measure(predictions, annotations, i / 20)["cost"], i / 20)
                              for i in range(1, 20))

        annotations = [tp.lire_annotations(path) for path in test]
        predictions = infer(model, test)
        classical = [(boxes, np.ones(len(boxes)), None) for boxes in map(baseline, test)]
        return {"threshold": threshold, "validation_cost": loss,
                "contrast": measure(classical, annotations, 0),
                "yolo": measure(predictions, annotations, threshold),
                "yolo_with_type": measure(predictions, annotations, threshold, typed=True)}
