#!/bin/bash
# Fetch YEASTRACT+ documented regulations with simultaneous DNA-binding AND expression evidence,
# via the public Regulation Matrix form (https://yeastract-plus.org/yeastract/scerevisiae/formregmatrix.php).
# Usage: fetch_yeastract.sh                 (all chunks)
#        fetch_yeastract.sh chunk_00 ...    (selected chunks)
# Chunks are 400-gene target lists made from yeastract_all_genes_query.txt (the gene list used
# for the paper, 7135 genes -> chunk_00 .. chunk_17).
# For each chunk: pos (TF acting as activator), neg (TF acting as inhibitor), all (either).
# Release: output goes to <data root>/grn/raw/yeastract, <data root> = $RESERVOIRRX_DATA or <repo>/data.
# YEASTRACT+ terms do not allow wholesale republication: keep the downloaded files private.
SRC="$(cd "$(dirname "$0")" && pwd)"
DATA="${RESERVOIRRX_DATA:-$SRC/../../data}"
mkdir -p "$DATA/grn/raw/yeastract" && cd "$DATA/grn/raw/yeastract" || exit 1
if [ ! -e all_genes_query.txt ]; then
  cp "$SRC/yeastract_all_genes_query.txt" all_genes_query.txt
  split -l 400 -d -a 2 all_genes_query.txt chunk_
fi
mkdir -p parts
B=https://yeastract-plus.org/yeastract/scerevisiae
if [ $# -eq 0 ]; then set -- $(ls chunk_* | sort); fi
for c in "$@"; do
  for q in "pos:t_pos=true" "neg:t_neg=true" "all:t_pos=true&t_neg=true"; do
    n=${q%%:*}; p=${q#*:}; o=parts/${c}_$n.tsv
    [ -e $o ] && continue
    curl -sL --max-time 200 "$B/regmatrix.php" --data-urlencode "regulated@$c" \
      --data "type=doc&evidence=and&$p&biggroup=0&subgroup=0&tfs=dbtfs&ext=png&submit=Generate" -o q.html
    if grep -q "No regulatory associations found" q.html; then : > $o; echo "$c $n none"; continue; fi
    f=$(grep -oE "tmp/RegulationTwoColumnTable[^\"]*tsv" q.html | head -1)
    if [ -n "$f" ]; then curl -s "$B/$f" -o $o; echo "$c $n $(wc -l < $o)"; else echo "$c $n FAILED"; fi
  done
done
rm -f q.html
