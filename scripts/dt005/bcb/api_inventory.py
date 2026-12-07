#!/usr/bin/env python3
"""Run INSIDE the BigCodeBench evaluation image (via sandbox.sh): the public attribute names (dir(), no leading underscore) of
every module the tasks import, plus every dotted prefix of a module-qualified call chain in the canonical programs that is
itself a module (os.path, numpy.random, scipy.stats ...), with the module's version. Input /sandbox/modules.json (the
candidate dotted names, from the static census); output /sandbox/api_inventory.json. Imports only; no task code runs."""
import importlib, inspect, json, sys, warnings
warnings.filterwarnings("ignore")
cands = json.load(open("/sandbox/modules.json"))
mods, failed, versions = {}, {}, {}


def try_mod(name):
    if name in mods or name in failed:
        return name in mods
    try:
        m = importlib.import_module(name)
    except Exception as e:
        # an attribute chain may name a submodule only reachable as an attribute (os.path): try getattr from the parent
        parent, _, last = name.rpartition(".")
        if parent and try_mod(parent):
            try:
                obj = getattr(importlib.import_module(parent), last, None)
                is_mod = inspect.ismodule(obj)
            except Exception:
                is_mod = False
            if is_mod:
                m = obj
            else:
                failed[name] = f"{type(e).__name__}"; return False
        else:
            failed[name] = f"{type(e).__name__}: {str(e)[:120]}"; return False
    mods[name] = sorted(a for a in dir(m) if not a.startswith("_"))
    top = name.split(".")[0]
    if top not in versions:
        try:
            versions[top] = getattr(importlib.import_module(top), "__version__", None)
        except Exception:
            versions[top] = None
    return True


for name in cands:
    try_mod(name)
    # every attribute of a loaded module that is itself a module becomes a module entry too (one level)
for name in list(mods):
    try:
        m = importlib.import_module(name)
    except Exception:
        continue
    for a in mods[name]:
        sub = f"{name}.{a}"
        if sub in mods:
            continue
        try:                         # lazy objects (django.conf.settings) raise on any attribute access, isinstance included
            obj = getattr(m, a)
            if not (inspect.ismodule(obj) and obj.__name__.split(".")[0] == name.split(".")[0]):
                continue
            mods[sub] = sorted(x for x in dir(obj) if not x.startswith("_"))
        except Exception:
            continue
json.dump({"python": sys.version.split()[0], "modules": mods, "versions": versions, "failed": failed}, open("/sandbox/api_inventory.json", "w"), indent=0)
print("modules", len(mods), "failed", len(failed), sorted(failed)[:20])
