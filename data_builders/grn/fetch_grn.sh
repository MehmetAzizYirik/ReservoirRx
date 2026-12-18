#!/bin/bash
# Download the raw GRN source files read by build_grn.py (except YEASTRACT+, see
# fetch_yeastract.sh). Files land in <data root>/grn/raw/, <data root> =
# $RESERVOIRRX_DATA or <repo>/data. URLs are those recorded in the build manifest
# (retrieved 2026-10-15). Sources are live databases; a new download may differ
# from the paper snapshot. Compare with data/CHECKSUMS.md5.
set -u
SRC="$(cd "$(dirname "$0")" && pwd)"
RAW="${RESERVOIRRX_DATA:-$SRC/../../data}/grn/raw"
mkdir -p "$RAW"/{ath_atrm,dmel_tflink,human_collectri,mtb_turkarslan2015,subtiwiki}
get() { [ -s "$2" ] && { echo "have $2"; return; }; echo "GET $1"; curl -sSL --retry 3 --max-time 600 -o "$2" "$1" || echo "FAILED $1"; }
# Arabidopsis ATRM (Jin et al. 2015)
get https://atrm.gao-lab.org/for_download/Regulations_in_ATRM.xlsx "$RAW/ath_atrm/Regulations_in_ATRM.xlsx"
# Drosophila TFLink small-scale (non-commercial use only)
get https://cdn.netbiol.org/tflink/download_files/TFLink_Drosophila_melanogaster_interactions_SS_simpleFormat_v1.0.tsv \
    "$RAW/dmel_tflink/TFLink_Drosophila_melanogaster_interactions_SS_simpleFormat_v1.0.tsv"
# M. tuberculosis, Turkarslan et al. 2015 Sci Data, Table 3 (figshare 10.6084/m9.figshare.1249805)
get https://ndownloader.figshare.com/files/1806331 "$RAW/mtb_turkarslan2015/Turkarslan2015_SciData_Table3.xlsx"
# Human CollecTRI via OmniPath (the builder expects this file name)
get "https://omnipathdb.org/interactions?datasets=collectri&genesymbols=yes&organisms=9606&loops=yes&fields=sources,references,curation_effort,extra_attrs&license=academic" \
    "$RAW/human_collectri/collectri_omnipath_9606_20261015.tsv"
# B. subtilis SubtiWiki: no stable direct URL. Export the regulation table at
#   https://subtiwiki.uni-goettingen.de/v4/regulation/exporter
# as CSV and save it as $RAW/subtiwiki/regulations-2026-10-15.csv (name read by build_grn.py).
[ -s "$RAW/subtiwiki/regulations-2026-10-15.csv" ] || echo "MANUAL: SubtiWiki export -> $RAW/subtiwiki/regulations-2026-10-15.csv"
