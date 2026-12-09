"""Which files under tests/ are scripts rather than pytest modules.

A test_*.py file with no test function runs its checks when it is executed (`python tests/<file>.py`; its docstring gives
the command). pytest must not import such a file: importing it runs the checks during collection, and the global state
they leave behind (patched attention functions, stubbed modules) leaks into every later test of the session. conftest.py
keeps pytest from collecting them, and test_scripts.py runs each one in its own interpreter instead.

A test is what pytest collects: a function or coroutine whose name starts with `test`, at module level (also inside an
if, try, with, loop or match block, but not under `if __name__ == "__main__":`), or in a class pytest collects: one whose
name starts with `Test` (nested classes included) or a subclass of a `...TestCase` class. A file that does not parse is
left to pytest, which reports the error."""
import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent


# compound statements whose blocks run when pytest imports the file, so a def in them is a module-level name
_BLOCKS = (ast.If, ast.Try, getattr(ast, "TryStar", ast.Try), ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While,
           getattr(ast, "Match", ast.If))
_MAIN_GUARD = {'__name__ == "__main__"', '"__main__" == __name__'}


def _has_test_function(path):
    def is_test_class(n):  # pytest's Test* classes, and every unittest TestCase subclass whatever its name
        return isinstance(n, ast.ClassDef) and (n.name.startswith("Test") or any(
            (b.attr if isinstance(b, ast.Attribute) else getattr(b, "id", "")).endswith("TestCase") for b in n.bases))

    def scan(body):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test"):
                return True
            if is_test_class(n) and scan(n.body):
                return True
            if isinstance(n, _BLOCKS):
                if isinstance(n, ast.If) and ast.unparse(n.test).replace("'", '"') in _MAIN_GUARD:
                    blocks = [n.orelse]  # the main guard's block does not run on import; its else does
                else:
                    blocks = [getattr(n, f, []) for f in ("body", "orelse", "finalbody")]
                    blocks += [h.body for h in getattr(n, "handlers", [])] + [c.body for c in getattr(n, "cases", [])]
                if any(scan(b) for b in blocks):
                    return True
        return False

    try:
        return scan(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body)
    except SyntaxError:
        return True


# test_*.py files without a test function, found rather than listed, so that a new one is isolated too
SCRIPT_TESTS = sorted(p.name for p in HERE.glob("test_*.py") if not _has_test_function(p))
# the end-to-end smoke run, a script that pytest would not collect by name
EXTRA_SCRIPTS = ["smoke_train.py"]
# scripts that take `<tokenizer-path> <workdir>`: a real Qwen3 tokenizer for a tiny random Qwen3
NEEDS_TOKENIZER = {"test_targets_model.py", "smoke_train.py"}
