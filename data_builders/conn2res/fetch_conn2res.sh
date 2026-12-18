#!/bin/bash
# Download the conn2res example data (Suarez et al. 2024 Nat Commun; Zenodo
# doi:10.5281/zenodo.10205004, data.zip, 19.8 MB, CC BY 4.0) and unpack it to
# <data root>/conn2res (<data root> = $RESERVOIRRX_DATA or <repo>/data), so that
# <data root>/conn2res/{human,macaque_modha,mouse,rat,drosophila}/ exist.
# Alternative: point CONN2RES_DATA at an existing conn2res examples/data folder.
set -eu
SRC="$(cd "$(dirname "$0")" && pwd)"
DATA="${RESERVOIRRX_DATA:-$SRC/../../data}"
OUT="$DATA/conn2res"
TMP="$(mktemp -d)"
curl -sSL --retry 3 -o "$TMP/data.zip" "https://zenodo.org/api/records/10205004/files/data.zip/content"
echo "expected md5 43b8f750d52a9c8bbb49e71c14cfcaa0"; (md5sum "$TMP/data.zip" 2>/dev/null || md5 "$TMP/data.zip")
unzip -q "$TMP/data.zip" -d "$TMP/x"
# the archive may or may not have a top-level data/ folder
SUB="$TMP/x"; [ -d "$TMP/x/data" ] && SUB="$TMP/x/data"
mkdir -p "$OUT"; cp -R "$SUB"/. "$OUT"/
rm -rf "$TMP"
ls "$OUT"
