"""Verify the manuscript results from saved draws and a recomputed S5 result."""
import argparse
import csv
import json
from pathlib import Path

from v6_common import np
from run_arm11_train_only import TITRATION, case_scores
from run_supplement_train_only import summary_f

RESULTS = Path(__file__).resolve().parents[1] / "v6_results"


def read(path):
    return json.loads(path.read_text())


def check_arm11():
    published = read(RESULTS / "manuscript/arm11.json")["cases"]
    by_case = {(row["name"], row["n"]): row for row in published}
    corrected = list((RESULTS / "manuscript/arm11_draws").glob("*.json"))
    if len(by_case) != len(corrected) or len(corrected) != 118:
        raise ValueError("Expected 118 unique Arm 11 cases")
    old_networks = {}
    cases = {}
    for path in sorted(corrected):
        draw = read(path)
        name, size = draw["name"], draw["size"]
        if name not in old_networks:
            old_networks[name] = read(RESULTS / "reference/arm11" / f"{name}.json")
        old = old_networks[name]["sizes"][str(size)]["battery"]
        scores = case_scores({key: {**old[key], **draw["corrected"][key]} for key in TITRATION})
        expected = by_case[name, size]["err"]
        np.testing.assert_allclose(list(scores.values()), [expected[key] for key in TITRATION],
                                   rtol=1e-10, atol=1e-12)
        cases[name, size] = scores["0.5"]
    improved = sum(value < 1 for value in cases.values())
    if (improved, len(cases)) != (95, 118):
        raise ValueError(f"Unexpected Arm 11 result: {improved}/{len(cases)}")
    print(f"Arm 11: {improved}/{len(cases)} (reaggregated from saved draws)")


def check_fly(directory):
    rows = [read(path)["result"] for path in sorted(directory.glob("*.json"))
            if path.name not in {"manifest.json", "summary.json"}]
    tasks = summary_f(rows)["tasks"]
    published = read(RESULTS / "manuscript/supplement/F/summary.json")["tasks"]
    for task, comparison in tasks.items():
        for key in ("predicted_signs", "shuffle_of_the_paper", "predicted_signs_per_source"):
            np.testing.assert_allclose(comparison[key], published[task][key], rtol=1e-6, atol=1e-8)
    expected = {"NARMA-10": 50, "Mackey-Glass": 50, "Lorenz": 48, "Channel-EQ": 50}
    paired = {task: comparison["paired_signed_below_positive"] for task, comparison in tasks.items()}
    if paired != expected:
        raise ValueError(f"Unexpected fly sign results: {paired}")
    print(f"Fly Lorenz: {paired['Lorenz']}/50")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s5", type=Path, default=Path("reproduced/s5.json"))
    parser.add_argument("--fly", type=Path, default=RESULTS / "manuscript/supplement/F")
    args = parser.parse_args()
    check_arm11()
    check_fly(args.fly)
    s5 = read(args.s5)
    shipped = read(RESULTS / "manuscript/s5.json")
    keys = ("r2_reservoir", "r2_memoryless", "r2_random_median", "r2_last_32_inputs", "r2_last_50_inputs")
    values = [s5[key] for key in keys]
    np.testing.assert_allclose(values, [shipped[key] for key in keys], rtol=1e-8, atol=1e-10)
    display = tuple(f"{value:.2f}" for value in values)
    if display != ("0.90", "0.35", "0.86", "0.93", "1.00"):
        raise ValueError(f"Unexpected S5 values: {display}")
    reference = RESULTS / "reference/s5"
    audit = read(args.s5.with_name(args.s5.stem + "_audit.json"))
    for version, expected in read(reference / "synth_h_values.json").items():
        observed = audit[version]
        for key in ("network", "nodes", "links", "window"):
            if observed[key] != expected[key]:
                raise ValueError(f"S5 sampling differs: {version}/{key}")
        score_keys = [key for key in expected if key.startswith("r2_")]
        np.testing.assert_allclose([observed[key] for key in score_keys],
                                   [expected[key] for key in score_keys], atol=2e-8, rtol=1e-8)
        for key, value in expected["random_summary"].items():
            np.testing.assert_allclose(observed["random_summary"][key], value, atol=2e-8, rtol=1e-8)
    prediction_name = args.s5.stem + "_paired_predictions.csv"
    with args.s5.with_name(prediction_name).open() as new, (reference / "s5_paired_predictions.csv").open() as old:
        actual_header, expected_header = next(csv.reader(new)), next(csv.reader(old))
        if actual_header != expected_header:
            raise ValueError("S5 prediction columns differ")
        actual = np.loadtxt(new, delimiter=",")
        expected = np.loadtxt(old, delimiter=",")
    if actual.shape != (720, len(expected_header)):
        raise ValueError(f"Unexpected S5 prediction shape: {actual.shape}")
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=1e-8)
    print("S5 R² (pathway/present/random/32-input/50-input): " + " / ".join(display))

    fly_log = RESULTS / "reference/fly_log"
    means = {condition: np.mean(read(fly_log / f"fly_{condition}_log.json")["nrmse"]["bio"]["NARMA-10"])
             for condition in ("signed", "signshuf")}
    if tuple(f"{value:.4f}" for value in means.values()) != ("0.5914", "0.5910"):
        raise ValueError(f"Unexpected log-weight fly errors: {means}")
    print(f"Log-weight fly NARMA-10 (predicted/shuffled): {means['signed']:.4f} / {means['signshuf']:.4f}")
