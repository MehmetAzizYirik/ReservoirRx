"""Collect approved-drug annotations from ChEMBL for the proteins of the 34 SIGNOR pathways."""
import os, re, json, glob, time, urllib.request, urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "biorc_signor_ko")
BASE = "https://www.ebi.ac.uk/chembl/api/data/"


def pages(endpoint, params):
    rows, offset = [], 0
    while True:
        url = BASE + endpoint + ".json?" + urllib.parse.urlencode(dict(params, format="json", limit=200, offset=offset))
        req = urllib.request.Request(url, headers={"User-Agent": "reservoirrx-academic"})
        for attempt in range(4):
            try:
                data = json.load(urllib.request.urlopen(req, timeout=120))
                break
            except Exception as exc:
                print("  retry", endpoint, exc, flush=True)
                time.sleep(4 * (attempt + 1))
        else:
            raise SystemExit("gave up on " + endpoint)
        body = [k for k in data if k != "page_meta"][0]
        rows += data[body]
        if not data["page_meta"]["next"]:
            return rows
        offset += 200
        time.sleep(0.2)


accessions = set()
for f in glob.glob(os.path.join(OUT, "parts", "*.json")):
    for node in json.load(open(f))["nodes"]:
        if node["type"] == "protein":
            accessions.add(node["id"].split("-")[0])
accessions = sorted(a for a in accessions if re.fullmatch(r"[A-Z0-9]{6,10}", a))
print("proteins to look up:", len(accessions), flush=True)

components = {}
for i in range(0, len(accessions), 40):
    chunk = accessions[i:i + 40]
    for row in pages("target", {"target_components__accession__in": ",".join(chunk),
                                "target_type": "SINGLE PROTEIN", "organism": "Homo sapiens"}):
        components[row["target_chembl_id"]] = [c["accession"] for c in row["target_components"]]
print("single-protein human entries:", len(components), flush=True)

records = []
keys = sorted(components)
for i in range(0, len(keys), 40):
    records += pages("mechanism", {"target_chembl_id__in": ",".join(keys[i:i + 40])})
print("mechanism rows:", len(records), flush=True)

drug_ids = sorted({r["molecule_chembl_id"] for r in records if r.get("molecule_chembl_id")})
drugs = {}
for i in range(0, len(drug_ids), 40):
    for row in pages("molecule", {"molecule_chembl_id__in": ",".join(drug_ids[i:i + 40])}):
        drugs[row["molecule_chembl_id"]] = {"phase": row.get("max_phase"), "name": row.get("pref_name")}

approved = {}
for r in records:
    info = drugs.get(r["molecule_chembl_id"], {})
    if info.get("phase") is None or float(info["phase"]) != 4.0:
        continue
    for acc in components[r["target_chembl_id"]]:
        if acc in accessions:
            approved.setdefault(acc, []).append({"drug": info.get("name"),
                                                 "molecule": r["molecule_chembl_id"],
                                                 "action": r.get("action_type"),
                                                 "mechanism": r.get("mechanism_of_action")})

status = json.load(urllib.request.urlopen(BASE + "status.json"))
json.dump({"source": "ChEMBL web services (EMBL-EBI)", "licence": "CC BY-SA 3.0",
           "release": status.get("chembl_db_version"), "release_date": status.get("chembl_release_date"),
           "fetched": time.ctime(), "queried": accessions, "targets": approved},
          open(os.path.join(OUT, "signor_chembl_targets.json"), "w"), indent=0)
print("proteins with an approved drug:", len(approved), "| release", status.get("chembl_db_version"), flush=True)
