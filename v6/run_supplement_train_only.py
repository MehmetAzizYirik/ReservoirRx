#!/usr/bin/env python3
"""Re-evaluate MG and Lorenz for the reported Arm14 and Arm16 E/F controls.

Run on Linux, in the original biorc conda environment. Original files are read
only. Arm14 stores a four-task mean per condition, so both the original and new
two-task means are calculated before replacing their contribution. Arm16 keeps
individual errors and its original E/F workers can run just the corrected tasks.
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np

CHANGED = ("Mackey-Glass", "Lorenz")
TASKS = ("NARMA-10", *CHANGED, "Channel-EQ")
CLASSES = ("brain", "crn", "signaling", "grn")
BASE_SETTING = "0.9_0.3"
A14 = R16 = OLD_TASKS = NEW_TASKS = NETWORKS = None
OLD_ROWS = {}
ROOT = OUTPUT = None


def read(path):
    with path.open() as stream:
        return json.load(stream)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, allow_nan=False)
    os.replace(tmp, path)


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrix_id(matrix):
    h = hashlib.sha256(str((matrix.shape, matrix.dtype)).encode())
    h.update(np.ascontiguousarray(matrix).view(np.uint8))
    return h.hexdigest()


def median(values):
    a = [x for x in values if x is not None and np.isfinite(x)]
    require(a, "No finite scores in an expected comparison.")
    return float(np.median(a))


def part_path(stage, name):
    return OUTPUT / stage / (name + ".json")


def legacy16(stage, name):
    return ROOT / "v6_results" / "reference" / "arm16" / stage / (name + ".json")


def old_arm11(name):
    return ROOT / "v6_results" / "reference" / "arm11" / (name + ".json")


def arm14(name):
    A14.TASKS = CHANGED
    A14.TD = OLD_TASKS
    legacy = {r["n"]: r for r in A14.job(name)}
    A14.TD = NEW_TASKS
    corrected = {r["n"]: r for r in A14.job(name)}
    source = read(old_arm11(name))
    require(set(legacy) == set(corrected) == {n for nm, n in OLD_ROWS if nm == name},
            f"Arm14 size mismatch for {name}")
    rows = []
    for n, before in legacy.items():
        battery = source["sizes"][str(n)]["battery"]
        old_task_average = np.mean([median(battery["0.5"][t]) /
                                    median(battery["0.0"][t]) for t in CHANGED])
        old_four_average = np.mean([median(battery["0.5"][t]) /
                                    median(battery["0.0"][t]) for t in TASKS])
        archived = OLD_ROWS[name, n]
        require(np.isclose(old_task_average, before[BASE_SETTING], rtol=1e-6, atol=1e-8)
                and np.isclose(old_four_average, archived[BASE_SETTING], rtol=1e-6, atol=1e-8),
                f"Could not reproduce original Arm14 reference for {name}/{n}")
        settings = {}
        for sr, leak in A14.SET:
            key = f"{sr}_{leak}"
            settings[key] = {"old_four": archived[key], "old_two": before[key],
                             "new_two": corrected[n][key],
                             "new_four": archived[key] + (corrected[n][key] - before[key]) / 2}
        rows.append({"name": name, "domain": before["domain"], "n": n, "settings": settings})
    return rows


def capture(part, name, obj, t0):
    return obj


def never_done(part, name):
    return False


def arm16e(name):
    old = read(legacy16("E", name))
    new = R16.job_e(name)
    require(old["domain"] == new["domain"] and set(old["sizes"]) == set(new["sizes"]),
            f"Arm16 E dataset differs for {name}")
    for n, draws in new["sizes"].items():
        before = old["sizes"][n]
        require(len(draws) == len(before), f"Arm16 E draw count differs for {name}/{n}")
        for original, updated in zip(before, draws):
            require(original["inst"] == updated["inst"] and
                    all(np.isclose(v, original["rho"][k], rtol=1e-6, atol=1e-8)
                        for k, v in updated["rho"].items()), f"Arm16 E topology differs: {name}/{n}")
            for key in ("own", "scale_of_all_positive", "scale_of_half_negative"):
                saved_tasks, new_tasks = original[key], updated[key]
                require((set(saved_tasks) == set(TASKS) and set(new_tasks) == set(CHANGED))
                        or (not saved_tasks and not new_tasks),
                        f"Arm16 E score slots differ: {name}/{n}/{key}")
                for task, errors in new_tasks.items():
                    require(set(errors) == set(saved_tasks[task]), f"Arm16 E sign fractions: {key}")
                saved_tasks.update(new_tasks)
    return {"name": name, "domain": old["domain"], "sizes": old["sizes"]}


def arm16f(name):
    old = read(legacy16("F", name))
    new = R16.job_f(name)
    require(set(old["nrmse"]) == set(TASKS) and set(new["nrmse"]) == set(CHANGED)
            and all(len(x) == 50 for x in list(old["nrmse"].values()) + list(new["nrmse"].values()))
            and np.isclose(old["negative_share_of_links"], new["negative_share_of_links"]),
            f"Arm16 F archive differs for {name}")
    # Independently check the archived first draw against the same matrix and seeds.
    W = R16.FLY[name]
    rng = np.random.default_rng(242)
    idx = np.sort(rng.choice(len(W), 200, replace=False))
    wi = rng.uniform(-1, 1, (200, 1))
    score = R16.err(W[np.ix_(idx, idx)], wi, OLD_TASKS["Mackey-Glass"], 0.9)
    require(np.isclose(score, old["nrmse"]["Mackey-Glass"][0], rtol=1e-6, atol=1e-8),
            f"Arm16 F original first draw differs for {name}")
    old["nrmse"].update(new["nrmse"])
    return {"name": name, "negative_share_of_links": new["negative_share_of_links"],
            "nrmse": old["nrmse"]}


def run_one(job):
    stage, name = job
    dest = part_path(stage, name)
    if dest.exists():
        return stage, name, 0
    start = time.monotonic()
    value = {"14": arm14, "E": arm16e, "F": arm16f}[stage](name)
    elapsed = time.monotonic() - start
    save(dest, {"seconds": elapsed, "result": value})
    return stage, name, elapsed


def describe(rows, key):
    v = [r[key] for r in rows]
    return {"cases": len(rows), "improved": sum(x < 1 for x in v),
            "median": median(v),
            "by_class": {c: median([r[key] for r in rows if r["domain"] == c])
                         for c in CLASSES if any(r["domain"] == c for r in rows)}}


def summary14(items):
    tidy = [{"name": r["name"], "domain": r["domain"], "n": r["n"],
             **{k: v["new_four"] for k, v in r["settings"].items()}}
            for item in items for r in item]
    require(len(tidy) == len(OLD_ROWS) == 118, "Arm14 expected 118 corrected comparisons.")
    return {"summary": {f"{s}_{l}": describe(tidy, f"{s}_{l}") for s, l in A14.SET}, "rows": tidy}


def summary_e(items):
    from scipy.stats import wilcoxon
    rows = []
    for item in items:
        for n, draws in item["sizes"].items():
            draws = [d for d in draws if d["scale_of_all_positive"]]
            if not draws or item["domain"] not in CLASSES:
                continue
            row = {"name": item["name"], "domain": item["domain"], "n": int(n)}
            for label, numerator, denominator in (("own", "own", "own"),
                    ("scale_of_all_positive", "scale_of_all_positive", "own"),
                    ("scale_of_half_negative", "own", "scale_of_half_negative")):
                row[label] = float(np.mean([
                    median([r[numerator][t]["0.5"] for r in draws]) /
                    median([r[denominator][t]["0.0"] for r in draws]) for t in TASKS]))
            rows.append(row)
    require(len(rows) == 118, "Arm16 E expected 118 corrected comparisons.")
    comparisons = {}
    for key in ("own", "scale_of_all_positive", "scale_of_half_negative"):
        groups = collections.defaultdict(list)
        for row in rows:
            groups[row["name"]].append(row[key])
        by_network = [np.mean(v) for v in groups.values()]
        comparisons[key] = {**describe(rows, key), "networks": len(groups),
                            "networks_lower": sum(bool(v < 1) for v in by_network),
                            "wilcoxon_p_networks": float(wilcoxon(np.array(by_network) - 1).pvalue)}
    return {"comparisons": comparisons, "rows": rows}


def summary_f(items):
    by = {v["name"]: v for v in items}
    tasks = {}
    for task in TASKS:
        relative = {k: float(np.mean(v["nrmse"][task]) / np.mean(by["positive"]["nrmse"][task]))
                    for k, v in by.items()}
        comparison = {"predicted_signs": relative["signed"],
                      "shuffle_of_the_paper": relative["shuffle_of_the_paper"],
                      "predicted_signs_per_source": relative["signed_per_source"],
                      "paired_signed_below_positive": int(np.sum(np.array(by["signed"]["nrmse"][task])
                                                                 < by["positive"]["nrmse"][task]))}
        for prefix, reference in (("link_shuffle", "signed"), ("source_shuffle", "signed_per_source")):
            values = [value for name, value in relative.items() if name.startswith(prefix + "_")]
            require(len(values) == 20, f"Missing {prefix} variants.")
            comparison[prefix] = {"n": len(values), "mean": float(np.mean(values)),
                                  "min": min(values), "max": max(values),
                                  "lower_than_reference": sum(v < relative[reference] for v in values)}
        tasks[task] = comparison
    return {"tasks": tasks}


def pilot_estimate(stage, names, pilot_name, workers):
    """Estimate load from the archived time of each network/variant on this host."""
    current = read(part_path(stage, pilot_name))["seconds"]
    # Arm14 wrote no per-network timers. Arm16 E is the closest timed reference:
    # same network sizes, subgraphs, draws and nonlinear evaluations.
    reference = "E" if stage == "14" else stage
    paths = {n: legacy16(reference, n) for n in names}
    if any(not p.exists() for p in paths.values()):
        return
    times = {n: read(p).get("seconds", 0) for n, p in paths.items()}
    if any(t <= 0 for t in times.values()):
        return
    scale = current / times[pilot_name]
    pending = [scale * t for n, t in times.items() if not part_path(stage, n).exists()]
    if pending:
        ideal = max(max(pending), sum(pending) / min(workers, len(pending)))
        print(f"Arm {stage}: rough remaining estimate {ideal/60:.1f} min with {workers} workers, "
              f"from one measured job and archived Arm16 {reference} timings; "
              "loading, process scheduling and competing server work can extend this.", flush=True)


def main():
    global ROOT, OUTPUT, A14, R16, OLD_TASKS, NEW_TASKS, NETWORKS, OLD_ROWS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path, help="Dedicated results directory (created automatically)")
    ap.add_argument("--stages", nargs="+", choices=["14", "E", "F"], default=["14", "E", "F"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pilot", action="store_true", help="Complete and cache one representative job per stage")
    args = ap.parse_args()
    require(args.workers > 0, "Workers must be positive.")
    ROOT = args.root.resolve()
    OUTPUT = args.out.resolve() if args.out else ROOT / "biorc_trainonly_supp_v1"
    v6 = ROOT / "v6"
    sys.path[:0] = [str(ROOT), str(v6)]
    os.chdir(ROOT)
    from run_arm11_train_only import train_only_tasks
    from tasks.benchmarks import generate_mackey_glass, generate_lorenz
    from v6_v7set import load_networks_v7

    if OUTPUT.exists() and any(OUTPUT.iterdir()) and not (OUTPUT / ".supplement-rerun").is_file():
        raise ValueError("Use an empty or previously initialised supplementary output directory.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".supplement-rerun").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import platform
        legacy_modules = [ROOT / f for f in ("reservoir.py", "tasks/benchmarks.py", "run_damicelli_aligned.py")]
        legacy_modules.extend(sorted(v6.glob("*.py")))
        import run_arm11_train_only
        files = [Path(__file__).resolve(), Path(run_arm11_train_only.__file__).resolve(), *legacy_modules]
        stamp = {"stage_code_sha256": {str(p): digest(p) for p in files},
                 "numpy": np.__version__, "python": platform.python_version(), "seed": 42}
        stages = list(dict.fromkeys(args.stages))
        OLD_TASKS = {"Mackey-Glass": generate_mackey_glass(3000, seed=42),
                     "Lorenz": generate_lorenz(3000, seed=42)}
        NEW_TASKS = train_only_tasks()
        require(set(NEW_TASKS) == set(CHANGED), "Expected only two corrected tasks.")
        if any(s in stages for s in ("14", "E")):
            NETWORKS = load_networks_v7(verbose=False)
        if "14" in stages:
            A14 = importlib.import_module("v6_arm14_settings")
            A14.NETS = NETWORKS
            original14 = ROOT / "v6_results" / "v6_arm14_settings.json"
            rows = read(original14)["rows"]
            OLD_ROWS = {(r["name"], r["n"]): r for r in rows}
            require(len(OLD_ROWS) == len(rows) == 118, "Incomplete Arm14 reference.")
        if any(s in stages for s in ("E", "F")):
            R16 = importlib.import_module("v6_arm16_review_checks2")
            R16.ROOT = str(ROOT)
            R16.NETS, R16.TASKDATA = NETWORKS, NEW_TASKS
            R16.write, R16.done = capture, never_done
        if "F" in stages:
            R16.FLY = R16.fly_variants()
        for stage in stages:
            if stage == "14":
                names = sorted({key[0] for key in OLD_ROWS})
                source_files = [original14, *(old_arm11(n) for n in names)]
            elif stage == "E":
                names = sorted(n for n, (dom, net) in NETWORKS.items()
                               if dom in CLASSES and len(net.adjacency) >= 16)
                source_files = [legacy16(stage, n) for n in names]
            else:
                names = sorted(R16.FLY)
                source_files = [legacy16(stage, n) for n in names]
            matrices = R16.FLY if stage == "F" else {n: NETWORKS[n][1].adjacency for n in names}
            stage_stamp = {**stamp, "original_data_sha256": {str(p): digest(p) for p in source_files},
                           "input_matrices_sha256": {n: matrix_id(matrices[n]) for n in names}}
            meta = OUTPUT / stage / "manifest.json"
            if meta.exists():
                require(read(meta) == stage_stamp, f"Input or code changed for stage {stage}. Use a new output directory.")
            else:
                save(meta, stage_stamp)
            selected = names
            if args.pilot:
                if stage == "F":
                    selected = ["signed"]
                else:
                    selected = [min((n for n in names if len(NETWORKS[n][1].adjacency) >= 64),
                                    key=lambda n: (len(NETWORKS[n][1].adjacency), n))]
            jobs = [(stage, n) for n in selected if not part_path(stage, n).exists()]
            start = time.monotonic()
            with multiprocessing.get_context("fork").Pool(min(args.workers, max(1, len(jobs)))) as pool:
                for i, (_, name, seconds) in enumerate(pool.imap_unordered(run_one, jobs), 1):
                    print(f"Arm {stage} {i}/{len(jobs)} {name} {seconds:.1f}s", flush=True)
            print(f"Arm {stage} elapsed this invocation: {(time.monotonic()-start)/60:.1f} min", flush=True)
            if args.pilot:
                pilot_estimate(stage, names, selected[0], args.workers)
                continue
            require(all(part_path(stage, n).is_file() for n in names), f"Incomplete stage {stage}")
            items = [read(part_path(stage, n))["result"] for n in names]
            summary = {"14": summary14, "E": summary_e, "F": summary_f}[stage](items)
            save(OUTPUT / stage / "summary.json", summary)
            print(OUTPUT / stage / "summary.json", flush=True)


if __name__ == "__main__":
    main()
