#!/usr/bin/env python3
"""DT-006 Qwen3-8B, lock PLAN/locks/DT-006-8B-OWNHEADS.lock.json amendment_1 (a pre-submission check, synthetic text only): the untrained
Qwen3-8B directory and the six trained final/ directories render the eval's chat prompt identically, as scripts/vllm_generate.py calls the
template (one user message, tokenize=False, add_generation_prompt=True, enable_thinking=True), and tokenize it to the same ids. The form of
the check Stage 1c's lock amendment 18 ran for Llama-3.1-8B and DeepSeek-R1-Distill-Llama-8B. Prints hashes and counts only.

  python scripts/dt006/stage1b_tokcheck_8b.py --durable $MISTILL_DURABLE
Exit 0 iff every directory matches the untrained model's rendering, ids and chat template.
"""
import argparse, hashlib, json, sys
from pathlib import Path

from transformers import AutoTokenizer

ARMS = ["vanilla_bf16__s0", "vanilla_bf16__s1", "mech_l0.1__s0", "mech_l0.1__s1",
        "mech_randheads_pool0_l0.1__s0", "mech_randheads_pool0_l0.1__s1"]
TEXT = "Synthetic test 0123456789 -- A00.0, B99.9; ünïcödé  spaces\n\nand\ttabs <think> tag </think> end.\n"


def h(x):
    return hashlib.sha256(str(x).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--durable", required=True)
    a = ap.parse_args()
    d = Path(a.durable)
    dirs = [d / "models/Qwen3-8B"] + [d / f"artifacts/DT-001/runs/Qwen3-8B__{x}/final" for x in ARMS]
    ref, ok = None, True
    for p in dirs:
        t = AutoTokenizer.from_pretrained(str(p))
        s = t.apply_chat_template([{"role": "user", "content": TEXT}], tokenize=False, add_generation_prompt=True,
                                  enable_thinking=True)
        i1 = t(s, add_special_tokens=True)["input_ids"]
        i0 = t(s, add_special_tokens=False)["input_ids"]
        # transformers 5 saves the template to chat_template.jinja instead of tokenizer_config.json (the trained final/ dirs);
        # the first run of this check (2026-11-11 03:4x EST) read only tokenizer_config.json and so flagged an empty template there.
        jinja = p / "chat_template.jinja"
        tmpl = jinja.read_text() if jinja.exists() else json.load(open(p / "tokenizer_config.json")).get("chat_template", "")
        sig = (h(s), h(i1), h(i0), len(i1), len(i0), h(tmpl))
        same = ref is None or sig == ref
        ok &= same
        name = str(p).split("/mistill/")[-1]
        print(f"  {name:70s} rendered {sig[0]} | ids(+special) {sig[1]} n={sig[3]} | ids(-special) {sig[2]} n={sig[4]} "
              f"| chat template {sig[5]}{'' if same else '   <<< DIFFERS'}")
        ref = ref or sig
    print("TOKCHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
