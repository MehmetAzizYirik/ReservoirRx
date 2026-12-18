#!/usr/bin/env bash
# Berg et al. 2026 Cell 189:5504, male CNS v1.0, CC BY 4.0, public GCS bucket.
# Downloads ~1.1 GB into <data root>/fly/male_cns_v1.0 (<data root> = $RESERVOIRRX_DATA
# or <repo>/data) and checks the MD5 sums of the files used for the paper.
# Only needed to rebuild data/fly/fly_hemilineage_graph.npz, which is shipped.
set -u
SRC="$(cd "$(dirname "$0")" && pwd)"
OUT="${RESERVOIRRX_DATA:-$SRC/../../data}/fly/male_cns_v1.0"
mkdir -p "$OUT" && cd "$OUT" || exit 1
B=https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome
for f in body-annotations-male-cns-v1.0-minconf-0.5.feather body-neurotransmitters-male-cns-v1.0.feather connectome-weights-male-cns-v1.0-minconf-0.5.feather; do
  echo "$(date "+%F %T") GET $f"; curl -sS -C - --retry 5 -o "$f" "$B/$f" && echo "$(date "+%F %T") OK $f"
done
md5sum -c "$SRC/MD5SUMS" 2>/dev/null || (command -v md5 >/dev/null && echo "check manually: md5 *.feather vs $SRC/MD5SUMS")
