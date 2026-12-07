#!/usr/bin/env python3
"""Run INSIDE the BigCodeBench evaluation image: report the interpreter, the bigcodebench package and the signatures / source
of the official checkers (untrusted_check, trusted_check, the ground-truth path of evaluate), and the sandbox's view of the
host (/work and /home must be invisible). Prints only."""
import inspect, os, sys, platform
print("python", sys.version.split()[0], platform.platform())
for p in ("/work", "/home", "/scratch", "/projects"):
    try:
        print("visible?", p, os.listdir(p)[:3])
    except Exception as e:
        print("invisible", p, type(e).__name__)
print("cwd", os.getcwd(), "HOME", os.environ.get("HOME"), "env keys", sorted(os.environ)[:12])
import bigcodebench, bigcodebench.eval as ev
print("bigcodebench", getattr(bigcodebench, "__version__", "?"), bigcodebench.__file__)
for name in ("untrusted_check", "trusted_check", "unsafe_execute"):
    f = getattr(ev, name, None)
    print("----", name, inspect.signature(f) if f else None)
try:
    import bigcodebench.evaluate as E
    src = inspect.getsource(E)
    i = src.find("def get_groundtruth"); print(src[i:i + 1600])
    j = src.find("def evaluate("); print(src[j:j + 900])
    k = src.find("def check_correctness"); print(src[k:k + 900])
except Exception as e:
    print("evaluate source:", e)
src = inspect.getsource(ev)
for key in ("def trusted_check", "def untrusted_check"):
    i = src.find(key); print(src[i:i + 2600])
import bigcodebench.eval.utils as U
s = inspect.getsource(U.reliability_guard); print(s[:3000])
