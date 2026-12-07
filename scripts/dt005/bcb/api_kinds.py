#!/usr/bin/env python3
"""Run INSIDE the BigCodeBench evaluation image (via sandbox.sh): the KIND of every attribute in /sandbox/api_inventory.json --
function (any callable that is not a class: functions, builtins, numpy ufuncs, callable instances), class, exception (a
BaseException subclass: raised or caught, not called as an API), module, noncallable (constants and data objects: numpy.pi,
os.environ, matplotlib.pyplot.rcParams), error (the attribute raised on access). Output /sandbox/api_kinds.json. Imports and
getattr only, as api_inventory.py; no task code runs. Read by bigcodebench_tci_r1 (record §6.5): noncallable and exception
attributes carry no trace-site event."""
import importlib, inspect, json, sys, warnings
from collections import Counter
warnings.filterwarnings("ignore")
inv = json.load(open("/sandbox/api_inventory.json"))["modules"]
kinds, failed, counts = {}, {}, Counter()


def load(name):
    try:
        return importlib.import_module(name)
    except Exception:
        # a submodule reachable only as an attribute (os.path): getattr from the parent, as api_inventory.py
        parent, _, last = name.rpartition(".")
        p = load(parent) if parent else None
        if p is not None:
            try:
                obj = getattr(p, last, None)
                if inspect.ismodule(obj):
                    return obj
            except Exception:
                pass
        return None


def kind(obj):
    if inspect.ismodule(obj):
        return "module"
    if isinstance(obj, type):
        return "exception" if issubclass(obj, BaseException) else "class"
    return "function" if callable(obj) else "noncallable"


for name, attrs in inv.items():
    m = load(name)
    if m is None:
        failed[name] = "import"; continue
    k = {}
    for a in attrs:
        try:
            k[a] = kind(getattr(m, a))
        except Exception:
            k[a] = "error"
        counts[k[a]] += 1
    kinds[name] = k
json.dump({"python": sys.version.split()[0], "kinds": kinds, "failed": failed, "counts": dict(counts)}, open("/sandbox/api_kinds.json", "w"), indent=0)
print("modules", len(kinds), "failed", len(failed), dict(counts), sorted(failed)[:20])
