"""Tokenizer audit for candidate students (DT-000 §0.1, check 1).

The HD instrument defines decision events at the token level: P1 at the token whose output is
the chapter letter, P2 at each following character. That was verified for Qwen3 (letter = one
token, then one token per character, in both spacing variants). A cross-family student may
tokenise the same code string differently -- Llama-3's tiktoken-style vocabulary merges digit
runs ("18" is one token) -- which changes which decisions exist as single-token contrasts.

For each tokenizer this reports, over all 5,651 inventory codes in both spacing variants:
  * chapter letter is exactly one token (must be 100% for P1 to be defined as in HD-001)
  * the tokenisation pattern of the remainder (how the characters chunk), with counts
  * how many of the character-level P2 decisions of the Qwen tokenisation survive as a
    single-token continuation under this tokenizer (token-level P2 coverage), and how many
    prefix-trie decisions exist at the token level instead
  * a sample of codes with their token pieces

Pure CPU. Writes a JSON report and prints the table that goes into the LOGBOOK.
"""
import argparse, json, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.events import encode_with_offsets  # noqa: E402

CATEGORY_LEN = 3


def audit(tok, codes, name):
    rep = {"tokenizer": name, "n_codes": len(codes)}
    char_next = defaultdict(set)                      # character-level trie (the Qwen reference)
    for c in codes:
        for k in range(len(c)):
            char_next[c[:k]].add(c[k])
    for spaced in (True, False):
        pre = " " if spaced else ""
        letter_single = 0
        patterns, samples = Counter(), {}
        tails = defaultdict(set)                      # token-level trie: prefix ids -> next ids
        n_char_decisions = n_char_single = 0
        for c in codes:
            ids, offs = encode_with_offsets(tok, pre + c)
            ps = [(pre + c)[a:b] for a, b in offs]
            letter_single += bool(ps) and ps[0].strip() == c[0]
            shape = "|".join("L" if i == 0 else ("d" * len(p) if p.isdigit() else ("." if p == "." else "a" * len(p)))
                             for i, p in enumerate(ps))
            patterns[shape] += 1
            samples.setdefault(shape, "|".join(ps))
            for k in range(1, len(ids)):
                tails[tuple(ids[:k])].add(ids[k])
            single = {(a, b) for a, b in offs if b - a == 1}
            for k in range(1, len(c)):
                if c[k].isalnum() and len(char_next[c[:k]]) > 1:
                    n_char_decisions += 1
                    n_char_single += (len(pre) + k, len(pre) + k + 1) in single
        n_tok_decisions = sum(1 for v in tails.values() if len(v) > 1)
        rep["spaced" if spaced else "unspaced"] = {
            "letter_single_token_rate": round(letter_single / len(codes), 4),
            "patterns": [(sh, n, samples[sh]) for sh, n in patterns.most_common(8)],
            "char_level_P2_decisions": n_char_decisions,
            "char_level_P2_single_token": n_char_single,
            "char_level_P2_coverage": round(n_char_single / max(n_char_decisions, 1), 4),
            "token_level_P2_decisions": n_tok_decisions,
        }
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--tokenizers", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    codes = sorted({c for c, _ in json.loads(Path(args.inventory).read_text())})
    reports = []
    for spec in args.tokenizers:
        name, path = spec.split("=", 1)
        tok = AutoTokenizer.from_pretrained(path)
        reports.append(audit(tok, codes, name))
    print(f"{'tokenizer':16s} {'variant':9s} {'letter=1tok':>11s} {'char P2 cov':>11s} {'tok P2 dec':>10s}  top patterns (shape:count, e.g.)")
    for r in reports:
        for v in ("spaced", "unspaced"):
            x = r[v]
            pats = "; ".join(f"{s}:{n} ({e})" for s, n, e in x["patterns"][:3])
            print(f"{r['tokenizer']:16s} {v:9s} {x['letter_single_token_rate']:11.3f} {x['char_level_P2_coverage']:11.3f} {x['token_level_P2_decisions']:10d}  {pats}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(reports, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
