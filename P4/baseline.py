"""Fit the frozen strong baselines using only grouped development frames."""

import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .risk import SEED, grouped_folds, risk_groups, summarize_groups


PENALTIES = (0.01, 0.1, 1.0, 10.0)
MAX_PIXELS = 4096


def choose_pixels(frame_id, count):
    # Frame identity stays stable across loading orders and fitting methods.
    from hashlib import sha256

    identity = int.from_bytes(sha256(frame_id.encode()).digest()[:8], "little")
    rng = np.random.default_rng([SEED, identity])
    return np.sort(rng.choice(count, min(MAX_PIXELS, count), replace=False))


def fit_model(x, target, weight, penalty, kind):
    mean = weight @ x
    scale = np.sqrt(weight @ (x - mean) ** 2)
    scale[scale == 0] = 1
    x = (x - mean) / scale
    target_mean = weight @ target
    if kind == "depth":
        covariance = x.T @ (weight[:, None] * x)
        coefficients = np.linalg.solve(
            covariance + penalty * np.eye(x.shape[1]), x.T @ (weight * (target - target_mean))
        )
        intercept = target_mean
    elif kind == "seg":
        if not 0 < target_mean < 1:
            raise ValueError("Logistic fitting requires correct and incorrect development pixels")

        def objective(theta):
            coefficients, intercept = theta[:-1], theta[-1]
            logits = x @ coefficients + intercept
            residual = weight * (expit(logits) - target)
            loss = weight @ (np.logaddexp(0, logits) - target * logits)
            loss += penalty / 2 * (coefficients @ coefficients)
            gradient = np.r_[x.T @ residual + penalty * coefficients, residual.sum()]
            return loss, gradient

        initial = np.r_[np.zeros(x.shape[1]), np.log(target_mean / (1 - target_mean))]
        result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                          options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 1000})
        if not result.success:
            raise RuntimeError(f"Logistic fit failed: {result.message}")
        coefficients, intercept = result.x[:-1], result.x[-1]
    else:
        raise ValueError(f"Unknown fit kind {kind}")
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coefficients": coefficients.tolist(),
        "intercept": float(intercept),
        "penalty": penalty,
    }


def predict(model, x):
    # Logits have the same mathematical order as logistic probabilities.
    return (x - model["mean"]) / model["scale"] @ model["coefficients"] + model["intercept"]


def sample_frames(records, load_frame):
    samples = []
    for record in records:
        x, target = load_frame(record)
        if x.ndim != 2 or target.shape != (len(x),) or not len(x):
            raise ValueError(f"Malformed development pixels in {record['frame']}")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(target)):
            raise ValueError(f"Nonfinite development feature or target in {record['frame']}")
        take = choose_pixels(record["frame"], len(x))
        samples.append((x[take], target[take]))
    return samples


def fit_grouped(records, load_frame, columns, kind):
    records = sorted(records, key=lambda row: row["frame"])
    folds = grouped_folds(row["cluster"] for row in records)
    samples = sample_frames(records, load_frame)

    def fit(indices, penalties):
        selected = [samples[i] for i in indices]
        x = np.concatenate([values for values, _ in selected], axis=0).astype(np.float64)
        target = np.concatenate([values for _, values in selected]).astype(np.float64)
        weight = np.concatenate([np.full(len(y), 1 / (len(y) * len(selected))) for _, y in selected])
        return {
            name: {p: fit_model(x[:, :len(names)], target, weight, p, kind) for p in penalties[name]}
            for name, names in columns.items()
        }

    scores = {name: {p: [] for p in PENALTIES} for name in columns}
    for fold in range(5):
        train = [i for i, row in enumerate(records) if folds[row["cluster"]] != fold]
        held = [row for row in records if folds[row["cluster"]] == fold]
        models = fit(train, {name: PENALTIES for name in columns})
        for row in held:
            x, target = load_frame(row)
            for name, names in columns.items():
                for penalty, model in models[name].items():
                    aurc, _ = summarize_groups(*risk_groups(predict(model, x[:, :len(names)]), target))
                    scores[name][penalty].append((row["frame"], aurc))
        print(f"Development fold {fold + 1}/5: {len(held)} full images scored", flush=True)

    mean_aurc = {
        name: {p: float(np.mean([score for _, score in images])) for p, images in by_penalty.items()}
        for name, by_penalty in scores.items()
    }
    chosen = {name: min(values, key=lambda p: (values[p], -p)) for name, values in mean_aurc.items()}
    final = fit(range(len(records)), {name: [p] for name, p in chosen.items()})
    return {
        "task": kind,
        "n_images": len(records),
        "n_clusters": len(folds),
        "folds": folds,
        "columns": columns,
        "development_mean_aurc": mean_aurc,
        "development_per_image_aurc": scores,
        "models": {name: models[chosen[name]] for name, models in final.items()},
    }


def read_fit(path, kind, columns, identity):
    fit = json.loads(path.read_text(encoding="utf-8"))
    if fit["task"] != kind or fit["columns"] != columns or fit["identity"] != identity:
        raise ValueError("The fitted baseline does not match the frozen input/model/preprocessing lock")
    return fit["models"]
