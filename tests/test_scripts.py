"""Runs each script-style test (tests/_script_tests.py) as its docstring says, `python tests/<file>.py` from the repository
root, in its own interpreter: one pytest test per script, which fails with the script's output if it exits non-zero.

The scripts that take `<tokenizer-path> <workdir>` (a real Qwen3 tokenizer for a tiny random Qwen3) read the tokenizer
from BCB_TOK, the variable test_task_bigcodebench.py reads, and get a fresh work folder; without BCB_TOK they are skipped.
`python scripts/ci/fetch_tokenizer.py <dir>` fetches the tokenizer the paper used and checks its sha256."""
import os
import subprocess
import sys

import pytest

from _script_tests import EXTRA_SCRIPTS, HERE, NEEDS_TOKENIZER, SCRIPT_TESTS

ROOT = HERE.parent
TAIL = 6000                      # characters of each stream shown when a script fails
TIMEOUT = 600                    # seconds per script; the slowest, smoke_train.py, takes about 3.5 min on 4 CPUs


def _text(stream):               # a timeout's captured output is bytes, even with text=True
    return stream.decode(errors="replace") if isinstance(stream, bytes) else (stream or "")


@pytest.mark.parametrize("script", SCRIPT_TESTS + EXTRA_SCRIPTS)
def test_script(script, tmp_path):
    args = []
    if script in NEEDS_TOKENIZER:
        tokenizer = os.environ.get("BCB_TOK")
        if not tokenizer:
            pytest.skip("needs a Qwen3 tokenizer: set BCB_TOK (python scripts/ci/fetch_tokenizer.py <dir> fetches it)")
        args = [tokenizer, str(tmp_path / "work")]
    try:
        run = subprocess.run([sys.executable, str(HERE / script), *args], cwd=ROOT, capture_output=True, text=True,
                             timeout=TIMEOUT)
    except subprocess.TimeoutExpired as e:
        pytest.fail(f"python tests/{script} did not finish within {TIMEOUT} s\n--- stdout (end)\n"
                    f"{_text(e.stdout)[-TAIL:]}\n--- stderr (end)\n{_text(e.stderr)[-TAIL:]}", pytrace=False)
    if run.returncode != 0:
        pytest.fail(f"python tests/{script} exited with {run.returncode}\n"
                    f"--- stdout (end)\n{run.stdout[-TAIL:]}\n--- stderr (end)\n{run.stderr[-TAIL:]}", pytrace=False)
