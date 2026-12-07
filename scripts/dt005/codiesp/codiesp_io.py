"""DT-006 CodiEsp-D Stage A: the readers every Stage A script shares (the release's layout, codes UPPERCASED at the boundary), the
bundled Spanish stop list (no new dependency), the per-document SHORTLIST rule (retriever top-K plus category completion) and the
seeded per-example shuffle the renderer applies -- one definition, imported by render_screen.py / inspect10.py / screen_native.py
(`sys.path.insert(0, <this dir>)`, since the scripts run under `python -I`). Public data (Zenodo 3837305, CC BY 4.0). CPU only."""
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

SEED = 20261027
CATEGORY_LEN = 3
CODE_RE = re.compile(r"[A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?")      # events.CODE_RE's shape, whole-string
SPLITS = ("train", "dev", "test")
REL = "final_dataset_v4_to_publish"

# The NLTK Spanish stop list (313 function words and auxiliary-verb forms), accent-stripped at load to match the vectorizer's
# strip_accents="unicode"; defined here so the retriever adds no dependency.
_STOP_ES = """de la que el en y a los del se las por un para con no una su al lo como más pero sus le ya o este sí porque esta entre
cuando muy sin sobre también me hasta hay donde quien desde todo nos durante todos uno les ni contra otros ese eso ante ellos e esto
mí antes algunos qué unos yo otro otras otra él tanto esa estos mucho quienes nada muchos cual poco ella estar estas algunas algo
nosotros mi mis tú te ti tu tus ellas nosotras vosotros vosotras os mío mía míos mías tuyo tuya tuyos tuyas suyo suya suyos suyas
nuestro nuestra nuestros nuestras vuestro vuestra vuestros vuestras esos esas estoy estás está estamos estáis están esté estés estemos
estéis estén estaré estarás estará estaremos estaréis estarán estaría estarías estaríamos estaríais estarían estaba estabas estábamos
estabais estaban estuve estuviste estuvo estuvimos estuvisteis estuvieron estuviera estuvieras estuviéramos estuvierais estuvieran
estuviese estuvieses estuviésemos estuvieseis estuviesen estando estado estada estados estadas estad he has ha hemos habéis han haya
hayas hayamos hayáis hayan habré habrás habrá habremos habréis habrán habría habrías habríamos habríais habrían había habías habíamos
habíais habían hube hubiste hubo hubimos hubisteis hubieron hubiera hubieras hubiéramos hubierais hubieran hubiese hubieses hubiésemos
hubieseis hubiesen habiendo habido habida habidos habidas soy eres es somos sois son sea seas seamos seáis sean seré serás será seremos
seréis serán sería serías seríamos seríais serían era eras éramos erais eran fui fuiste fue fuimos fuisteis fueron fuera fueras fuéramos
fuerais fueran fuese fueses fuésemos fueseis fuesen sintiendo sentido sentida sentidos sentidas siente sentid tengo tienes tiene tenemos
tenéis tienen tenga tengas tengamos tengáis tengan tendré tendrás tendrá tendremos tendréis tendrán tendría tendrías tendríamos
tendríais tendrían tenía tenías teníamos teníais tenían tuve tuviste tuvo tuvimos tuvisteis tuvieron tuviera tuvieras tuviéramos
tuvierais tuvieran tuviese tuvieses tuviésemos tuvieseis tuviesen teniendo tenido tenida tenidos tenidas tened""".split()


def strip_accents(s):
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))


SPANISH_STOP = sorted({strip_accents(w) for w in _STOP_ES})


def norm_code(c):
    return str(c).strip().upper()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def split_dir(raw, split):
    return Path(raw) / REL / split


def doc_ids(raw, split):
    """Every document of the split (the text files), sorted."""
    return sorted(p.stem for p in (split_dir(raw, split) / "text_files").glob("*.txt"))


def read_text(raw, split, doc_id, lang="es"):
    sub = "text_files" if lang == "es" else "text_files_en"
    return (split_dir(raw, split) / sub / f"{doc_id}.txt").read_text(encoding="utf-8")


def read_D(raw, split):
    """doc_id -> [codes] (uppercase, file order, duplicates kept so the data card can count them)."""
    out = defaultdict(list)
    for l in (split_dir(raw, split) / f"{split}D.tsv").read_text(encoding="utf-8").splitlines():
        if l.strip():
            i, c = l.split("\t")[:2]
            out[i].append(norm_code(c))
    return dict(out)


def read_X(raw, split):
    """[(doc_id, label, code uppercase, evidence term, positions)] -- the X track (DIAGNOSTICO rows = the D codes' evidence)."""
    rows = []
    for l in (split_dir(raw, split) / f"{split}X.tsv").read_text(encoding="utf-8").splitlines():
        if l.strip():
            f = l.split("\t")
            rows.append((f[0], f[1], norm_code(f[2]), f[3] if len(f) > 3 else "", f[4] if len(f) > 4 else ""))
    return rows


def read_codes_file(path):
    """codiesp-D_codes.tsv -> {CODE: (es, en)}; the chapter lines (`Cap.02`, ...) are skipped and returned separately."""
    codes, skipped = {}, []
    for l in Path(path).read_text(encoding="utf-8").splitlines():
        f = l.rstrip("\n").split("\t")
        c = norm_code(f[0])
        if CODE_RE.fullmatch(c):
            codes[c] = (f[1].strip() if len(f) > 1 else "", f[2].strip() if len(f) > 2 else "")
        elif l.strip():
            skipped.append(f[0])
    return codes, skipped


def read_inventory(path):
    """inventory.json ([[code, desc], ...]) -> ordered dict code -> desc (uppercase)."""
    return {norm_code(c): d for c, d in json.loads(Path(path).read_text(encoding="utf-8"))}


def category_members(codes):
    cat = defaultdict(list)
    for c in sorted(codes):
        cat[c[:CATEGORY_LEN]].append(c)
    return cat


def shortlist(ranked, k, complete_top, cat_members):
    """The per-document shortlist: the top-k retrieved codes (rank order), then the inventory siblings (same 3-character category)
    of the top-min(complete_top, k) retrieved codes -- the clinical rule (scripts/mimic_retriever.py Retriever.shortlist: K = 1000
    with the top-200 completed). Returns [(code, rank | None)]; a completed sibling that was itself retrieved beyond k keeps no rank."""
    top = [norm_code(c) for c in ranked[:k]]
    out, seen = [], set()
    for r, c in enumerate(top, 1):
        if c not in seen:
            seen.add(c); out.append((c, r))
    n = k if complete_top is None or complete_top < 0 else min(complete_top, k)
    for c in top[:n]:
        for s in cat_members.get(c[:CATEGORY_LEN], []):
            if s not in seen:
                seen.add(s); out.append((s, None))
    return out


def example_shuffle(items, doc_id, seed=0):
    """The clinical renderer's per-example shuffle (build_mimic_shortlist_set.py): seeded by sha256(f"{seed}:{doc_id}")."""
    items = list(items)
    random.Random(int(hashlib.sha256(f"{seed}:{doc_id}".encode()).hexdigest()[:8], 16)).shuffle(items)
    return items


def read_ranking(path):
    """retrieval_v1/<set>_top500.jsonl -> doc_id -> [[code, score], ...]."""
    out = {}
    for l in Path(path).read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l); out[r["doc_id"]] = r["ranked"]
    return out
