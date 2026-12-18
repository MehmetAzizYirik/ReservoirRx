#!/usr/bin/env python
"""Compare the built networks in the data root with the paper's versions.

Reads data/network_fingerprints.json (shape, link count, sum and MD5 of every
2-D numeric array in each .npz used for the paper) and reports, per file,
'ok', 'DIFFERENT' or 'missing'. The .npz files themselves are not byte-stable
across builds (zip timestamps), so their arrays are compared instead.

Usage:  python data_builders/check_data.py
        (data root = $RESERVOIRRX_DATA or <repo>/data)
"""
import argparse
import hashlib, json, os, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.abspath(os.environ.get("RESERVOIRRX_DATA", os.path.join(REPO, "data")))


def fingerprint(a):
    return {"shape": list(a.shape), "nnz": int((a != 0).sum()), "sum": round(float(a.sum()), 6),
            "md5": hashlib.md5(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-missing", action="store_true",
                        help="Check shipped inputs without requiring external data")
    args = parser.parse_args()
    ref = json.load(open(os.path.join(REPO, "data", "network_fingerprints.json")))
    counts = {"ok": 0, "DIFFERENT": 0, "missing": 0}
    for rel, arrays in sorted(ref.items()):
        path = os.path.join(DATA, rel)
        if not os.path.exists(path):
            status = "missing"
        else:
            z = np.load(path, allow_pickle=True)
            same = all(k in z.files and fingerprint(z[k]) == v for k, v in arrays.items())
            status = "ok" if same else "DIFFERENT"
        counts[status] += 1
        if status != "ok":
            print(f"{status:9s} {rel}")
    print(f"data root {DATA}: {counts}")
    c2r = os.environ.get("CONN2RES_DATA", os.path.join(DATA, "conn2res"))
    missing_external = 0
    for path in (os.path.join(DATA, "crn", "iJO1366.xml"), os.path.join(DATA, "crn", "iMM904.xml"),
                 os.path.join(c2r, "human", "consensus_0.npy"), os.path.join(c2r, "mouse", "conn.csv")):
        if not os.path.exists(path):
            print(f"missing   {path}")
            missing_external += 1
    failed = counts["DIFFERENT"] or (not args.allow_missing and (counts["missing"] + missing_external))
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
