"""scripts/dt005/render_screen.py for the tests of its CodiEsp rows (test_codiesp_pilot_rank_train.py, test_render_screen_lang.py).

render_screen imports get_task from mistill.tasks at module level, and mistill.tasks imports torch; these tests exercise only
codiesp_rows, so mistill.tasks is stubbed while render_screen is imported. sys.modules is put back afterwards: a stub left in
place would hand every later test of the same pytest session a get_task that returns None."""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SWAPPED = ("mistill", "mistill.tasks", "render_screen")


def import_render_screen():
    saved = {name: sys.modules.get(name) for name in _SWAPPED}
    stub = types.ModuleType("mistill.tasks")
    stub.get_task = lambda name: None
    sys.modules.setdefault("mistill", types.ModuleType("mistill"))
    sys.modules["mistill.tasks"] = stub
    sys.modules.pop("render_screen", None)
    scripts = str(ROOT / "scripts" / "dt005")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    try:
        import render_screen
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return render_screen
