"""DT-005 EURLEX Stage A: parse the EuroVoc SKOS core release (eurovoc_in_skos_core_concepts.rdf) into a per-id JSON table
(English prefLabel / altLabels, broader / narrower / related, microthesaurus schemes, top-concept flags, notation) and
compare it with the dataset's descriptor file (eurovoc_concepts.jsonl). Public data. CPU only.

  python -I parse_eurovoc.py --rdf <taxonomy/raw/eurovoc_in_skos_core_concepts.rdf> --concepts <raw/eurovoc_concepts.jsonl> --out <taxonomy/eurovoc_4.24.json>
"""
import argparse, json
from collections import Counter
from lxml import etree

RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
SKOS = "{http://www.w3.org/2004/02/skos/core#}"
XML = "{http://www.w3.org/XML/1998/namespace}"
EV = "http://eurovoc.europa.eu/"
THESAURUS = "100141"


def short(u):
    return u[len(EV):] if u and u.startswith(EV) else u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rdf", required=True); ap.add_argument("--concepts", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tab, types = {}, Counter()
    for _, el in etree.iterparse(a.rdf, events=("end",), tag=RDF + "Description"):
        cid = short(el.get(RDF + "about"))
        r = {"pref_en": None, "alt_en": [], "broader": [], "narrower": [], "related": [], "schemes": [], "top_of": [], "notation": None, "types": []}
        for c in el:
            t, res = c.tag, c.get(RDF + "resource")
            if t == RDF + "type":
                r["types"].append(res.rsplit("#", 1)[-1]); types[res] += 1
            elif t == SKOS + "prefLabel" and c.get(XML + "lang") == "en":
                r["pref_en"] = (c.text or "").strip()
            elif t == SKOS + "altLabel" and c.get(XML + "lang") == "en":
                r["alt_en"].append((c.text or "").strip())
            elif t == SKOS + "broader":
                r["broader"].append(short(res))
            elif t == SKOS + "narrower":
                r["narrower"].append(short(res))
            elif t == SKOS + "related":
                r["related"].append(short(res))
            elif t == SKOS + "inScheme":
                r["schemes"].append(short(res))
            elif t == SKOS + "topConceptOf":
                r["top_of"].append(short(res))
            elif t == SKOS + "notation":
                r["notation"] = (c.text or "").strip()
        r["microthesauri"] = sorted(s for s in r["schemes"] if s != THESAURUS)
        tab[cid] = r
        el.clear()
    print("descriptions", len(tab), "types", dict(types))
    ds = [json.loads(l) for l in open(a.concepts)]
    ids = [d["id"] for d in ds]
    missing = [i for i in ids if i not in tab]
    mism = [(d["id"], d["title"], tab[d["id"]]["pref_en"]) for d in ds if d["id"] in tab and (tab[d["id"]]["pref_en"] or "") != d["title"]]
    mism_cf = [m for m in mism if (m[2] or "").casefold() != m[1].casefold()]
    print("dataset ids", len(ids), "missing from 4.24", len(missing), "title != prefLabel@en", len(mism), "(case-folded", len(mism_cf), ")")
    print("examples of mismatches", mism_cf[:12])
    print("examples of missing", missing[:15])
    json.dump({"source": "EuroVoc 4.24, release 20260708-0, eurovoc_in_skos_core_concepts.rdf", "concepts": tab,
               "dataset_ids_missing": missing, "title_mismatch": [list(m) for m in mism]}, open(a.out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
