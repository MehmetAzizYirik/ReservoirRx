"""Recompute the concentration-history example from the packaged pathway."""
import argparse
import csv
import json
from pathlib import Path

from v6_common import DATA, np, scale_to_sr, spectral_radius, stable_seed, SR_EPS
from v6_arm1_damicelli import match_density
from v6_arm8_sizecurve import random_connected_subgraph
from v6_native_set import largest_wcc


def compute():
    name, n, window, steps = "signor_tca", 32, 25, 2400
    with np.load(Path(DATA) / "signaling" / f"{name}.npz") as data:
        adjacency = data["W"]
    idx = largest_wcc(adjacency)
    adjacency = adjacency[np.ix_(idx, idx)]
    rng = np.random.default_rng(stable_seed(name, 424242))
    subgraph = random_connected_subgraph(adjacency, n, rng)
    weights = rng.uniform(-1, 1, subgraph.shape)
    pathway = np.where(subgraph != 0, weights, 0.0)
    input_weights = rng.uniform(-1, 1, (n, 1))[:, 0]
    t = np.arange(steps)
    signal = (0.5 + 0.22 * np.sin(2 * np.pi * t / 190)
              + 0.14 * np.sin(2 * np.pi * t / 61 + 1.1)
              + 0.09 * np.sin(2 * np.pi * t / 23 + 2.3)
              + 0.02 * rng.standard_normal(steps))
    cumulative = np.r_[0.0, np.cumsum(signal)]
    means = (cumulative[window:] - cumulative[:-window]) / window
    first = 2 * window - 1
    original, corrected = np.full(steps, np.nan), np.full(steps, np.nan)
    original[first:] = means[window - 1:-1] - means[:-window]
    corrected[first:] = means[window:] - means[:-window]
    windows = np.lib.stride_tricks.sliding_window_view(signal, 2 * window)
    np.testing.assert_allclose(corrected[first:],
                               windows[:, window:].mean(1) - windows[:, :window].mean(1),
                               rtol=0, atol=1e-12)
    lags = np.pad(windows[:, ::-1], ((first, 0), (0, 0)), mode="edge")
    train = slice(200, int(0.7 * steps))
    test = slice(train.stop, steps)

    def states(matrix):
        matrix = scale_to_sr(matrix, 0.9)[0]
        history = np.empty((steps, n))
        state = np.zeros(n)
        for i, value in enumerate(signal):
            state = 0.7 * state + 0.3 * np.tanh(input_weights * value + matrix @ state)
            history[i] = state
        return history

    def predict(features, target):
        design = np.column_stack((features, np.ones(steps)))
        fit = design[train]
        coef = np.linalg.solve(fit.T @ fit + 1e-6 * np.eye(fit.shape[1]), fit.T @ target[train])
        return design @ coef

    def r2(prediction, target):
        y = target[test]
        return float(1 - np.sum((y - prediction[test]) ** 2) / np.sum((y - y.mean()) ** 2))

    activity = states(pathway)
    random_states = []
    links = int(np.count_nonzero(pathway))
    for i in range(20):
        control_rng = np.random.default_rng(stable_seed(name, 424300 + i))
        control = match_density(weights, links, control_rng)
        for _ in range(200):
            if spectral_radius(control) >= SR_EPS:
                break
            control = match_density(weights, links, control_rng)
        random_states.append(states(control))

    predictions = {"step": t[test], "input": signal[test]}
    audit = {}
    for version, target in (("original", original), ("corrected", corrected)):
        from_pathway = predict(activity, target)
        from_present = predict(signal[:, None], target)
        random_scores = [r2(predict(history, target), target) for history in random_states]
        pathway_score = r2(from_pathway, target)
        audit[version] = {
            "network": name, "nodes": n, "links": links, "window": window,
            "r2_pathway": pathway_score, "r2_present_level": r2(from_present, target),
            "r2_two_inputs_now_and_25_steps_ago": r2(predict(lags[:, [0, window]], target), target),
            "r2_last_50_inputs": r2(predict(lags, target), target),
            "r2_last_32_inputs": r2(predict(lags[:, :n], target), target),
            "random_summary": {"n": len(random_scores), "min": min(random_scores),
                               "median": float(np.median(random_scores)), "max": max(random_scores),
                               "above": sum(value > pathway_score for value in random_scores)},
        }
        predictions.update({f"{version}_target": target[test],
                            f"{version}_pathway": from_pathway[test],
                            f"{version}_present": from_present[test]})

    example = audit["corrected"]
    displayed = slice(test.start, test.start + 420)
    result = {
        "network": name, "nodes": n, "window": window, "links": links,
        "t": t[displayed].tolist(), "biomarker": signal[displayed].tolist(),
        "states": activity[displayed, :6].T.tolist(), "wanted": corrected[displayed].tolist(),
        "reservoir": predictions["corrected_pathway"][:420].tolist(),
        "memoryless": predictions["corrected_present"][:420].tolist(),
        "r2_reservoir": example["r2_pathway"], "r2_memoryless": example["r2_present_level"],
        "r2_random_reservoirs": random_scores,
        "r2_random_median": example["random_summary"]["median"],
        "r2_last_32_inputs": example["r2_last_32_inputs"],
        "r2_last_50_inputs": example["r2_last_50_inputs"],
    }
    return result, audit, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduced/s5.json"))
    args = parser.parse_args()
    result, audit, predictions = compute()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    args.out.with_name(args.out.stem + "_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    with args.out.with_name(args.out.stem + "_paired_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(predictions)
        writer.writerows(zip(*predictions.values()))
    print("S5 R² (pathway/present/random/32-input/50-input): "
          f"{result['r2_reservoir']:.6f} / {result['r2_memoryless']:.6f} / "
          f"{result['r2_random_median']:.6f} / {result['r2_last_32_inputs']:.6f} / "
          f"{result['r2_last_50_inputs']:.6f}")
