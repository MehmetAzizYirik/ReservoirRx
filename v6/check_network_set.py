"""Check the final analysis network set against the published Table S1."""
import csv
from pathlib import Path

from v6_common import np
from v6_v7set import load_networks_v7

TABLE = Path(__file__).resolve().parents[1] / "v6_results/tables/S1_Table_networks.csv"


def main():
    with TABLE.open(newline="") as stream:
        expected = {row["network"]: row for row in csv.DictReader(stream)}
    actual = load_networks_v7()
    errors = [f"Missing network: {name}" for name in sorted(expected.keys() - actual.keys())]
    errors += [f"Unexpected network: {name}" for name in sorted(actual.keys() - expected.keys())]
    for name in sorted(expected.keys() & actual.keys()):
        domain, network = actual[name]
        matrix = network.adjacency
        observed = (domain, len(matrix), np.count_nonzero(matrix), np.count_nonzero(np.diag(matrix)))
        row = expected[name]
        reference = (row["class"], int(row["nodes_used"]), int(row["links"]), int(row["self_loops"]))
        if observed != reference:
            errors.append(f"{name}: expected {reference}, found {observed}")
    if errors:
        raise SystemExit("\n".join(errors))
    eligible = sum(row["sizes_entered"] != "none (< 16 nodes)" for row in expected.values())
    print(f"Table S1 network set verified: {len(actual)} screened, {eligible} eligible.")


if __name__ == "__main__":
    main()
