#!/bin/bash
# Download the two BiGG genome-scale models used as CRNs (iJO1366, iMM904) into
# <data root>/crn (<data root> = $RESERVOIRRX_DATA or <repo>/data).
# BiGG Models (King et al. 2016, NAR 44:D515) are free to use; not redistributed here
# because of their size (18 MB). The six BioModels SBML files (CC0) are shipped in data/crn.
set -u
SRC="$(cd "$(dirname "$0")" && pwd)"
OUT="${RESERVOIRRX_DATA:-$SRC/../../data}/crn"
mkdir -p "$OUT"
for m in iJO1366 iMM904; do
  [ -s "$OUT/$m.xml" ] && { echo "have $m"; continue; }
  curl -sSL --retry 3 -o "$OUT/$m.xml" "http://bigg.ucsd.edu/static/models/$m.xml" && echo "OK $m"
done
echo "compare with data/CHECKSUMS.md5 (crn/iJO1366.xml, crn/iMM904.xml)"
