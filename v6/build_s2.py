"""Rebuild Table S2, including ESP pass rates, from Arm 10 and Arm 13 draws."""
import argparse
import csv
import json
from pathlib import Path

from v6_common import np

ROOT = Path(__file__).resolve().parents[1]
STORED = ROOT / "v6_results"
HEADER = [
    "network", "class", "size", "MC_bio_norank_over_random", "SR_bio_norank_over_random",
    "MC_bio_rank_over_random", "MC_bio_norank_over_selfloop_matched_random",
    "MC_bio_norank_over_degree_rewired", "fraction_nodes_on_cycle", "largest_SCC_fraction",
    "reciprocity", "density", "echo_state_pass_rate_bio_norank", "echo_state_pass_rate_random",
]


def read(path):
    return json.loads(path.read_text())


def write_s2(out, summary, arm10, arm13):
    rows = sorted(read(summary)["rows"], key=lambda r: (r["name"], r["n"]))
    output = []
    for r in rows:
        name, size = r["name"], str(r["n"])
        conditions = read(arm10 / f"{name}.json")["sizes"][size]["conds"]
        esp = read(arm13 / f"{name}.json")["sizes"][size]
        capacity = {key: float(np.median(conditions[key]["mc"])) for key in
                    ("bio_norank", "rnd_density_diag", "deg_rewired")}
        passes = [round(float(np.mean([d["converged"] for d in esp[key]])), 4)
                  for key in ("bio_norank", "random")]
        ratios = [r["mc"], r["sr"], r["rank"],
                  capacity["bio_norank"] / capacity["rnd_density_diag"],
                  capacity["bio_norank"] / capacity["deg_rewired"]]
        topology = [r[key] for key in ("cyc_frac", "scc_frac", "reciprocity", "density")]
        output.append([name, r["domain"], size, *[round(x, 4) for x in ratios],
                       *[round(x, 3) for x in topology], *passes])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduced/S2_Table_results.csv"))
    args = parser.parse_args()
    write_s2(args.out, STORED / "v6_arm10_summary.json", STORED / "reference/arm10",
             STORED / "reference/arm13")
