#!/usr/bin/env python3
"""Replay only Mackey–Glass and Lorenz for ReservoirRx Arm 11. See --help."""
import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from statistics import median

TITRATION = ("0.0", "0.25", "0.5", "native")
CORRECTED = ("Mackey-Glass", "Lorenz")
TASKS = ("NARMA-10", *CORRECTED, "Channel-EQ")
ARCHIVE_DIR = "v6_results/reference/arm11"
# Large read-only matrices are shared with the Linux workers through fork().
NETS, ARCHIVES, TASKDATA, LEGACY_MG = {}, {}, {}, None
OUT = None


def train_only_tasks():
    """Re-express each original task in units fitted only to its training input.

    The generators return globally transformed values Z=(X-a)/b. With b>0,
    (Z-mean_train(Z))/sd_train(Z) equals (X-mean_train(X))/sd_train(X).
    Applying this to all four arrays retains the original one-step targets.
    """
    import numpy as np
    from tasks.benchmarks import generate_mackey_glass, generate_lorenz

    tasks = {}
    for name, factory in zip(CORRECTED, (generate_mackey_glass, generate_lorenz)):
        task = factory(3000, seed=42)
        if (len(task.train_input), len(task.test_input)) != (2100, 900):
            raise ValueError(f"Unexpected split in {name}")
        center = task.train_input.mean(axis=0)
        scale = task.train_input.std(axis=0)
        if not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError(f"Unusable training scale for {name}")
        fields = ("train_input", "test_input", "train_target", "test_target")
        tasks[name] = replace(task, **{k: (getattr(task, k)-center)/scale for k in fields})
    return tasks


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(obj, stream, allow_nan=False, indent=1)
        stream.write("\n")
    os.replace(tmp, path)


def median_finite(values):
    import numpy as np
    values = [x for x in values if x is not None and np.isfinite(x)]
    if not values:
        raise ValueError("No finite errors to aggregate")
    return float(np.median(values))


def case_scores(battery):
    import numpy as np
    reference = {t: median_finite(battery["0.0"][t]) for t in TASKS}
    if min(reference.values()) <= 0:
        raise ValueError("Non-positive task reference")
    return {k: float(np.mean([median_finite(battery[k][t])/reference[t] for t in TASKS]))
            for k in TITRATION}


def read_checkpoint(job):
    name, n, signature = job
    path = OUT / "parts" / f"{name}__{n}.json"
    if path.exists():
        part = json.loads(path.read_text())
        if part.get("signature") != signature:
            raise ValueError(f"{path} belongs to another input/configuration. Select a fresh --out directory.")
        return part


def recompute(job):
    import numpy as np
    from run_damicelli_aligned import run_esn
    from v6_common import stable_seed
    from v6_arm8_sizecurve import random_connected_subgraph
    from v6_arm11_ei_v7 import signed, INST, FR

    name, n, signature = job
    tick = time.monotonic()
    old = ARCHIVES[name]["sizes"][str(n)]
    before = old["battery"]
    expected = len(old["damicelli_mc"]["0.0"])
    if any(len(before[k][t]) != expected for k in TITRATION for t in TASKS):
        raise ValueError(f"Inconsistent archived draw counts: {name}/{n}")
    corrected = {k: {t: [] for t in CORRECTED} for k in TITRATION}
    accepted, check = [], None
    for inst in range(INST):
        rng = np.random.default_rng(stable_seed(name, 70_000*n + inst))
        B = random_connected_subgraph(NETS[name][1].adjacency, n, rng)
        if B is None:
            continue
        order = rng.permutation(np.count_nonzero(B))
        # Arm11 sampled MC magnitudes and MC input weights here from this RNG.
        # Those draws must still be consumed to retain the original W1 and W2.
        rng.uniform(-1, 1, B.shape)
        rng.uniform(-1, 1, (n, 1))
        W1, W2 = rng.uniform(-1, 1, (n, 1)), rng.uniform(-1, 1, (n, 2))
        matrices = {str(f): signed(np.abs(B), f, order) for f in FR}
        matrices["native"] = B
        if check is None:
            # Replay one archived prediction per network/size before accepting new results.
            val = run_esn(matrices["0.0"], W1, LEGACY_MG, sr=.9, leak=.3, ridge=1e-6, washout=100)
            ref = before["0.0"]["Mackey-Glass"][0]
            if ref is None or not np.isclose(val, ref, rtol=2e-5, atol=2e-8):
                raise ValueError(f"Original Mackey–Glass result not reproduced at {name}/{n}: {val} vs {ref}")
            check = {"legacy_MG": float(val), "archived_MG": ref}
        for t, td in TASKDATA.items():
            wi = W2 if td.train_input.shape[1] == 2 else W1
            for k, matrix in matrices.items():
                val = run_esn(matrix, wi, td, sr=.9, leak=.3, ridge=1e-6, washout=100)
                if not np.isfinite(val):
                    raise ValueError(f"Invalid corrected score at {name}/{n}/{inst}/{k}/{t}")
                corrected[k][t].append(float(val))
        accepted.append(inst)
    if len(accepted) != expected:
        raise ValueError(f"Changed sampling for {name}/{n}: {len(accepted)} vs archived {expected}")
    part = {"name": name, "size": n, "signature": signature, "draw_indices": accepted,
            "seconds": time.monotonic()-tick, "original_check": check, "corrected": corrected}
    write_json(OUT / "parts" / f"{name}__{n}.json", part)
    return name, n, part["seconds"]


def make_jobs(root):
    import numpy as np
    files = [Path(__file__), root / "tasks/benchmarks.py", root / "run_damicelli_aligned.py",
             root / "reservoir.py", *(root/"v6"/f for f in (
                 "v6_arm11_ei_v7.py", "v6_arm8_sizecurve.py", "v6_common.py", "v6_v7set.py"))]
    fingerprint = hashlib.sha256()
    fingerprint.update(np.__version__.encode())
    for path in files:
        fingerprint.update(path.read_bytes())
    jobs = []
    for name, orig in sorted(ARCHIVES.items()):
        sizes = [(int(s), v) for s, v in orig["sizes"].items() if v["damicelli_mc"]["0.0"]]
        if not sizes:
            continue
        if name not in NETS or NETS[name][0] != orig["domain"]:
            raise ValueError(f"Missing/changed network: {name}")
        network_hash = fingerprint.copy()
        matrix = np.ascontiguousarray(NETS[name][1].adjacency)
        network_hash.update(str(matrix.shape).encode())
        network_hash.update(str(matrix.dtype).encode())
        network_hash.update(memoryview(matrix).cast("B"))
        network_hash.update(json.dumps(orig, sort_keys=True).encode())
        for n, _ in sizes:
            jobs.append((name, n, network_hash.hexdigest()))
    baseline = sum(case_scores(ARCHIVES[name]["sizes"][str(n)]["battery"])["0.5"] < 1
                   for name, n, _ in jobs)
    if (len(jobs), baseline) != (118, 96):
        raise ValueError(f"Original data differ from manuscript: found {baseline}/{len(jobs)}; expected 96/118.")
    return jobs


def choose_pilot(jobs, completed):
    pilot = []
    for n in (16, 32, 64):
        options = sorted((j for j in jobs if j[1] == n), key=lambda j: len(NETS[j[0]][1].adjacency))
        for job in (options[len(options)//4], options[3*len(options)//4]):
            if job[:2] not in completed and job not in pilot:
                pilot.append(job)
    return pilot


def show_eta(jobs, durations, workers):
    missing = [n for name, n, _ in jobs if (name,n) not in durations]
    if not missing:
        return
    per_size = {n: [v for (_, s), v in durations.items() if s == n] for n in set(missing)}
    if all(per_size.values()):
        work = sum(median(per_size[n]) for n in missing)
        approx = max(work/min(len(missing), workers), max(median(per_size[n]) for n in missing))
        print(f"Estimated remaining compute at {workers} workers: {approx/60:.1f} min "
              "(measured by size, excludes startup; server load may change).", flush=True)


def summarize(jobs):
    import numpy as np
    from scipy.stats import wilcoxon
    cases, changed = [], []
    for job in sorted(jobs):
        name, n, _ = job
        orig = ARCHIVES[name]["sizes"][str(n)]
        old = case_scores(orig["battery"])
        part = read_checkpoint(job)
        merged = {k: {**orig["battery"][k], **part["corrected"][k]} for k in TITRATION}
        err = case_scores(merged)
        mc = {k: median_finite(v) for k, v in orig["damicelli_mc"].items()}
        cases.append({"name": name, "domain": ARCHIVES[name]["domain"], "n": n,
                      "mc": mc, "err": err, "original_err": old})
        if (old["0.5"] < 1) != (err["0.5"] < 1):
            changed.append({"network":name, "size":n, "old":old["0.5"], "new":err["0.5"]})
    improvements = sum(c["err"]["0.5"] < 1 for c in cases)
    grouped = defaultdict(list)
    for c in cases:
        grouped[c["domain"]].append(c)
    by_domain = {}
    for dom, cs in grouped.items():
        by_domain[dom] = {
            "cases":len(cs), "battery_improved":sum(c["err"]["0.5"] < 1 for c in cs),
            "err_median":{k:median(c["err"][k] for c in cs) for k in TITRATION},
            "err_iqr":{k:np.percentile([c["err"][k] for c in cs], [25,75]).tolist() for k in TITRATION}}
    summary = {"cases":len(cases), "original_battery_improved":96, "battery_improved":improvements,
               "battery_wilcoxon_p":float(wilcoxon([c["err"]["0.5"]-1 for c in cases]).pvalue),
               "by_domain":by_domain}
    write_json(OUT/"v6_arm11_summary_train_only.json",
               {"summary":summary, "cases":cases, "changed_classifications":changed})
    print(f"Original 96/118; train-only scaling {improvements}/{len(cases)}. Results: {OUT}", flush=True)


def run(args, root):
    from tasks.benchmarks import generate_mackey_glass
    from v6_v7set import load_networks_v7
    global NETS, TASKDATA, LEGACY_MG, ARCHIVES
    source = root / ARCHIVE_DIR
    for path in sorted(source.glob("*.json")):
        data = json.loads(path.read_text())
        if data["name"] != path.stem:
            raise ValueError(f"Unexpected part name: {path}")
        ARCHIVES[data["name"]] = data
    if not ARCHIVES:
        raise FileNotFoundError(f"Original per-network Arm11 outputs required: {source}")
    NETS = load_networks_v7(verbose=True)
    TASKDATA = train_only_tasks()
    LEGACY_MG = generate_mackey_glass(3000, seed=42)
    jobs = make_jobs(root)
    durations = {}
    for job in jobs:
        part = read_checkpoint(job)
        if part is not None:
            durations[job[:2]] = part["seconds"]
    print(f"Original 96/118 verified. Compatible completed cases: {len(durations)}/118.", flush=True)
    pilot = choose_pilot(jobs, durations)
    start = time.monotonic()
    def process(pool, batch):
        for name, n, sec in pool.imap_unordered(recompute, batch):
            durations[name,n] = sec
            print(f"[{len(durations)}/118] {name}, n={n}, {sec:.1f}s", flush=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        process(pool, pilot)
        show_eta(jobs, durations, args.workers)
        if not args.pilot:
            remaining = sorted((j for j in jobs if j[:2] not in durations), key=lambda j: -j[1])
            process(pool, remaining)
    if len(durations) == len(jobs):
        summarize(jobs)
    else:
        print("Pilot saved; use the same command without --pilot to finish.", flush=True)
    print(f"Compute wall time this invocation: {(time.monotonic()-start)/60:.2f} min.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="biorc repository on the server")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pilot", action="store_true", help="run up to two reusable cases per size and estimate remaining time")
    parser.add_argument("--out", type=Path, help="independent checkpoint/output directory (default ROOT/biorc_train_only_arm11)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.root.resolve()
    global OUT
    OUT = args.out.resolve() if args.out else root/"biorc_train_only_arm11"
    original_dirs = (root/"v6_results", root/"data")
    if any(OUT == d or d in OUT.parents for d in original_dirs) or OUT == root:
        parser.error("--out must be separate from original results")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    os.chdir(root)
    sys.path[:0] = [str(root/"v6"), str(root)]
    (OUT/"parts").mkdir(parents=True, exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, f"A run is already active in {OUT}\n")
        run(args, root)


if __name__ == "__main__":
    main()
