#!/bin/bash
# Download the SIGNOR pathway files read by build_signor.py into
# <data root>/signaling/raw (<data root> = $RESERVOIRRX_DATA or <repo>/data).
# SIGNOR is CC BY 4.0. It is a live database: a new download may differ from the
# 2026-10-15 snapshot used in the paper. The networks built from that snapshot are
# shipped in data/signaling/, so this step is only needed to rebuild them.
set -u
SRC="$(cd "$(dirname "$0")" && pwd)"
RAW="${RESERVOIRRX_DATA:-$SRC/../../data}/signaling/raw"
B="https://signor.uniroma2.it/getPathwayData.php"
mkdir -p "$RAW/per_pathway"
curl -sS --retry 3 -o "$RAW/pathway_list.tsv"          "$B?list"
curl -sS --retry 3 -o "$RAW/pathway_descriptions.tsv"  "$B?description"
curl -sS --retry 3 -o "$RAW/all_pathway_relations.tsv" "$B?relations"
# per-pathway files: only used to cross-check the bulk file
cut -f1 "$RAW/pathway_list.tsv" | while read -r id; do
  [ -n "$id" ] || continue
  curl -sS --retry 3 -o "$RAW/per_pathway/${id//\//_}.tsv" "$B?pathway=$id&relations=only"
done
echo "done: $(wc -l < "$RAW/pathway_list.tsv") pathways listed"
