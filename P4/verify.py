"""Check the frozen scoring definitions on small arrays with known results."""

import itertools
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import assessment
from .baseline import fit_model, predict
from .depth_nyu.evaluate import depth_layers, structure
from .risk import BOOTSTRAPS, COVERAGE, SEED, paired_cluster_interval, risk_groups, summarize_groups
from .seg_acdc.evaluate import aggregate_forward, confusion, native_features, segmentation_layers


def verify_risk():
    errors = np.array([3., 0., 2., 1., 4.])
    scores = np.array([0., 0., 1., 2., 2.])
    curves = []
    for left, right in itertools.product(itertools.permutations([0, 1]), itertools.permutations([3, 4])):
        curves.append(np.cumsum(errors[[*left, 2, *right]]) / np.arange(1, 6))
    expected = np.mean(curves, axis=0)
    aurc, curve = summarize_groups(*risk_groups(scores, errors))
    np.testing.assert_allclose(aurc, expected.mean(), atol=1e-12)
    np.testing.assert_array_equal(curve, expected[(COVERAGE * 5 + 99) // 100 - 1])
    shuffled = [4, 1, 2, 3, 0]
    np.testing.assert_allclose(summarize_groups(*risk_groups(scores[shuffled], errors[shuffled]))[0], aurc)
    oracle, _ = summarize_groups(*risk_groups(errors, errors))
    np.testing.assert_allclose(oracle, np.mean(np.cumsum(np.sort(errors)) / np.arange(1, 6)))
    tied, _ = summarize_groups(*risk_groups(np.zeros_like(errors), errors))
    np.testing.assert_allclose(tied, errors.mean())

    paired = np.array([2., -1., 2., 4., 3.])
    cluster = np.array(["a", "b", "b", "b", "c"])
    groups = sorted(set(cluster))
    draws = np.random.default_rng(SEED).integers(len(groups), size=(BOOTSTRAPS, len(groups)))
    outcomes = [np.concatenate([paired[cluster == groups[i]] for i in sample]).mean() for sample in draws]
    interval = paired_cluster_interval(paired, cluster)
    np.testing.assert_allclose(interval["ci95"], np.percentile(outcomes, [2.5, 97.5]), atol=1e-12)
    assert interval["gain"] == paired.mean()


def verify_depth():
    original = np.array([0.1, 1.5, 2.1, 1., 8.])
    flip = np.array([0.2, 5., 1., 2.5, 7.])
    difference = np.abs(np.log(original) - np.log(flip))
    normalized = 2 * np.abs(original - flip) / (original + flip)
    np.testing.assert_allclose(normalized, 2 * np.tanh(difference / 2), atol=1e-12)
    np.testing.assert_array_equal(np.argsort(normalized), np.argsort(difference))
    truth = np.ones((9, 12), dtype=np.float64)
    truth[:, 6:] = 1.25
    truth[4, 1] = 0
    valid = truth > 0
    layers, sides = depth_layers(truth, valid)
    assert np.all(layers["boundary"][:, 3:9])
    assert not layers["all"][4, 1]
    assert layers["missing_neighbors"][4, 2] and not layers["interior"][4, 2]
    assert np.all(sides["jump_near"][:, 5]) and np.all(sides["jump_far"][:, 6])
    np.testing.assert_allclose(structure(np.ones((5, 7))), 0, atol=1e-12)

    x = np.arange(8, dtype=float).reshape(-1, 1)
    w = np.full(len(x), 1 / len(x))
    ridge = fit_model(x, x[:, 0] / 10, w, 0.1, "depth")
    logistic = fit_model(x, x[:, 0] >= 4, w, 0.1, "seg")
    for model in (ridge, logistic):
        assert np.all(np.diff(predict(model, x)) > 0)


def verify_seg():
    labels = np.zeros((8, 10), dtype=np.uint8)
    labels[:, 6:] = 1
    labels[2, 2] = 255
    obscured = np.zeros_like(labels)
    obscured[2, 2:4] = 1
    layers = segmentation_layers(labels, obscured)
    assert int(layers["all"].sum()) == 79
    assert int(layers["ambiguous"].sum()) == 1
    assert not layers["boundary"][2, 2]
    assert np.all(layers["boundary"][:, 3:9])
    assert np.all(layers["interior"][:, -1])
    assert "ambiguous" not in segmentation_layers(labels)
    original_pred = np.zeros_like(labels)
    matrix = np.asarray(confusion(labels, original_pred, layers["all"]))
    assert matrix[0, 0] == 47 and matrix[1, 0] == 32 and matrix.sum() == 79

    o = np.zeros((19, *labels.shape), dtype=np.float32)
    o[0], o[1] = 0.6, 0.4
    flip = o[[1, 0, *range(2, 19)]].copy()
    flip[0], flip[1] = 0.2, 0.8
    stats = {"wall_seconds": 0.25, "network_calls": 1, "peak_bytes": None}
    pred = [("O", o, stats), ("F", flip, stats), ("G", o, stats)]
    frame = native_features(np.zeros((*labels.shape, 3), dtype=np.uint8), labels, None, pred)
    np.testing.assert_allclose(frame["support_flip"], 0.6, atol=1e-6)
    np.testing.assert_allclose(frame["mean_dist_risk_flip"], 0.4, atol=1e-6)
    np.testing.assert_allclose(frame["tv_flip"], 0.4, atol=1e-6)
    assert frame["error"][1, 6] and not frame["error"][1, 0]
    assert np.all(frame["hard_flip"] == 1)

    import json

    records = [{"frame": "f0", "cluster": "site", "weather": "rainy"}]
    with TemporaryDirectory(dir=Path(__file__).parent / "runtime") as directory:
        out = Path(directory)
        assessment.evaluate(
            records,
            lambda _: ({**segmentation_layers(labels), "empty": np.zeros_like(labels, dtype=bool)},
                       {"error": frame["error"]}, {name: frame[name] for name in ("entropy", "support_flip")},
                       json.loads(frame["diagnostics"].item())),
            out, [("entropy", "support_flip")], {}, {}, aggregate_forward,
        )
        assessment.replay(out, aggregate_forward)
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert summary["forward"]["mean_flip"]["corrected"] == 32
        assert summary["forward"]["mean_flip"]["broken"] == 47
        empty = next(r for r in summary["strata"] if r["layer"] == "empty")
        assert empty["empty_images"] == 1 and empty["images"] == empty["pixels"] == 0


def main():
    (Path(__file__).parent / "runtime").mkdir(exist_ok=True)
    verify_risk()
    verify_depth()
    verify_seg()
    print("Verified tie-aware risk, cluster sampling, depth geometry, semantic labels and CPU replay")


if __name__ == "__main__":
    main()
