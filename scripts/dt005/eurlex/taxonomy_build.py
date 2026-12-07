"""DT-005 EURLEX Stage A: the frozen taxonomy table for the 7,201 dataset ids -- the dataset's own title (the descriptor the
prompts use), EuroVoc 4.24's English prefLabel / altLabels, broader / narrower / related (restricted to concept ids), the
microthesauri with their domain, top-concept flags, deprecated flag + replacement (official SPARQL endpoint). Prints the
coverage of the ids observed in train / dev / test and the sibling statistics (siblings = concepts sharing a broader term).
Public data, CPU only.

  python -I taxonomy_build.py --parsed <eurovoc_4.24_parsed.json> --deprecated <eurovoc_deprecated_sparql.json>
      --mt <eurovoc_mt_domains_sparql.json> --concepts <raw/eurovoc_concepts.jsonl> --raw <raw/> --out <eurovoc_4.24.json>
"""
import argparse, json
from collections import Counter, defaultdict


def main():
    ap = argparse.ArgumentParser()
    for k in ("parsed", "deprecated", "mt", "concepts", "raw", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    P = json.load(open(a.parsed))["concepts"]
    dep = {}
    for b in json.load(open(a.deprecated))["results"]["bindings"]:
        cid = b["c"]["value"].rsplit("/", 1)[-1]
        dep.setdefault(cid, set())
        if "rb" in b:
            dep[cid].add(b["rb"]["value"].rsplit("/", 1)[-1])
    mts = {}
    for b in json.load(open(a.mt))["results"]["bindings"]:
        mts[b["mt"]["value"].rsplit("/", 1)[-1]] = {"label": b["mtl"]["value"], "domain": b["dom"]["value"].rsplit("/", 1)[-1], "domain_label": b["doml"]["value"]}
    ds = [json.loads(l) for l in open(a.concepts)]
    concept_ids = {k for k, v in P.items() if "Concept" in v["types"]}
    tab = {}
    for d in ds:
        p = P[d["id"]]
        tab[d["id"]] = {"title": d["title"], "pref_en_4_24": p["pref_en"], "alt_en_4_24": p["alt_en"],
                        "broader": [x for x in p["broader"] if x in concept_ids], "narrower": [x for x in p["narrower"] if x in concept_ids],
                        "related": [x for x in p["related"] if x in concept_ids], "microthesauri": [m for m in p["microthesauri"] if m in mts],
                        "domains": sorted({mts[m]["domain_label"] for m in p["microthesauri"] if m in mts}),
                        "top_concept_of": p["top_of"], "deprecated": d["id"] in dep, "replaced_by": sorted(dep.get(d["id"], ()))}
    # observed ids
    obs = {}
    for split in ("train", "dev", "test"):
        c = Counter()
        for l in open(a.raw + f"/{split}.jsonl"):
            c.update(json.loads(l)["eurovoc_concepts"])
        obs[split] = c
    observed = set().union(*[set(c) for c in obs.values()])
    print(f"observed ids: train {len(obs['train'])}, dev {len(obs['dev'])}, test {len(obs['test'])} (count only), union {len(observed)}")
    print(f"observed ids absent from the 7,201 descriptor file: {len(observed - set(tab))}")
    O = [tab[i] for i in observed if i in tab]
    print(f"of the {len(O)} observed: with >=1 broader {sum(bool(t['broader']) for t in O)}, top concepts (no broader) {sum(not t['broader'] for t in O)}, "
          f"with >=1 MT {sum(bool(t['microthesauri']) for t in O)}, deprecated {sum(t['deprecated'] for t in O)}, 4.24 label changed {sum(t['title'] != t['pref_en_4_24'] for t in O)}")
    # siblings among observed: share a broader term; also BT/NT pairs among observed; MT sizes over observed
    kids = defaultdict(set)
    for i in observed:
        for b in tab[i]["broader"]:
            kids[b].add(i)
    n_sib = sum(1 for i in observed if any(len(kids[b] - {i}) > 0 for b in tab[i]["broader"]))
    n_btnt = sum(1 for i in observed if any(b in observed for b in tab[i]["broader"]) or any(n in observed for n in tab[i]["narrower"]))
    print(f"observed with >=1 observed sibling (shared broader term) {n_sib}; with an observed broader or narrower concept {n_btnt}")
    mt_size = Counter(m for i in observed for m in tab[i]["microthesauri"])
    sz = sorted(mt_size.values())
    print(f"MT sizes over observed ids: {len(mt_size)} MTs, min {sz[0]}, median {sz[len(sz)//2]}, max {sz[-1]}; ids in >1 MT {sum(len(tab[i]['microthesauri']) > 1 for i in observed)}")
    json.dump({"source": {"skos": "EuroVoc 4.24, release 20260708-0 (eurovoc_in_skos_core_concepts.rdf)", "deprecated_and_mt": "publications.europa.eu/webapi/rdf/sparql, queried 2026-10-27"},
               "microthesauri": mts, "concepts": tab, "observed_counts": {k: dict(v) for k, v in obs.items() if k != "test"},
               "observed_union": sorted(observed)}, open(a.out, "w"), ensure_ascii=False, indent=0)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
