"""SKAB valve failures. Split entire runs before computing any statistics."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from outils import tp_utils as tp

SENSORS = [name for name in tp.SKAB_CAPTEURS if name not in ("Temperature", "Thermocouple")]
FLOW = SENSORS.index("Volume Flow RateRMS")
WINDOW, STEP = 32, 4


def load_or_train(windows):
    # Same six-channel convolutional autoencoder as in brique3.
    model = nn.Sequential(
        nn.Conv1d(6, 16, 5, stride=2, padding=2), nn.ReLU(),
        nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),
        nn.Conv1d(32, 8, 3, padding=1),
        nn.ConvTranspose1d(8, 32, 4, stride=2, padding=1), nn.ReLU(),
        nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
        nn.Conv1d(16, 6, 3, padding=1),
    )
    weights = Path(__file__).parent / "poids/pump_train_0_3.pt"
    if weights.exists():
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    else:
        model, _ = tp.entrainer_autoencodeur(model, windows.transpose(0, 2, 1), epoques=30, lr=5e-4)
        torch.save(model.cpu().state_dict(), weights)
    return model.cpu().eval()


@torch.no_grad()
def score(model, windows, frame):
    signal = torch.from_numpy(windows).transpose(1, 2)
    error = (model(signal) - signal).square().mean(dim=2)
    scores = {"flow": abs(windows[:, :, FLOW].mean(axis=1)),
              "autoencoder": error[:, FLOW].numpy()}
    # A window becomes available at its last sample.
    times = frame["datetime"].to_numpy()
    fault = np.flatnonzero(frame["anomaly"].to_numpy())
    elapsed = (times[WINDOW - 1::STEP] - times[fault[0]]) / np.timedelta64(1, "s")
    return scores, elapsed, float((times[fault[-1]] - times[fault[0]]) / np.timedelta64(1, "s"))


def evaluate(runs, method, threshold, consecutive):
    details = {}
    delays = []
    false = 0
    for name, (scores, elapsed, duration) in runs.items():
        above = scores[method] > threshold
        sustained = np.convolve(above, np.ones(consecutive), mode="valid") == consecutive
        starts = sustained & ~np.r_[False, sustained[:-1]]
        alarms = elapsed[consecutive - 1:][starts]
        during = alarms[(alarms >= 0) & (alarms <= duration)]
        count = len(alarms) - len(during)
        false += count
        if len(during):
            delays.append(float(during[0]))
        details[name] = {"delay": float(during[0]) if len(during) else None, "false": count}
    missed = len(runs) - len(delays)
    return {"missed": missed, "false": false, "cost": 10 * missed + false,
            "delay": float(np.mean(delays)) if delays else None, "runs": details}


def tune(runs, method):
    scores = np.concatenate([values[method] for values, _, _ in runs.values()])
    candidates = []
    for threshold in np.unique(np.quantile(scores, np.linspace(0.3, 0.999, 300))):
        for n in range(1, 6):
            result = evaluate(runs, method, threshold, n)
            delay = result["delay"]
            candidates.append((result["cost"], delay if delay is not None else np.inf, n, threshold))
    return min(candidates)


def run():
    tp.fixer_graine(0)
    data = tp.charger_skab()
    valves = data["valve1"]
    normal = [frame.iloc[:400] for frame in valves[:4]]
    samples = np.concatenate([frame[SENSORS].to_numpy() for frame in normal])
    mean, scale = samples.mean(axis=0), samples.std(axis=0)

    def windows(frame):
        values = (frame[SENSORS].to_numpy() - mean) / (scale + 1e-8)
        return tp.fenetres_glissantes(values.astype(np.float32), WINDOW, STEP)

    model = load_or_train(np.concatenate([windows(frame) for frame in normal]))
    validation = {i: score(model, windows(valves[i]), valves[i]) for i in range(4, 8)}
    settings = {method: tune(validation, method) for method in ("flow", "autoencoder")}
    test = {i: score(model, windows(valves[i]), valves[i]) for i in range(8, 16)}
    results = {}
    for method, (cost, _, n, threshold) in settings.items():
        results[method] = {"threshold": threshold, "consecutive": n, "validation_cost": cost,
                           **evaluate(test, method, threshold, n)}
    return results
