"""pytest configuration for tests/.

The script-style test files (found by tests/_script_tests.py: test_*.py files without a test function) are not collected:
importing one runs its checks at collection and leaks their global state into later tests (test_targets_model.py would
also read pytest's own arguments as its inputs). tests/test_scripts.py runs each of them in its own interpreter instead,
so `python -m pytest` still runs every test."""
from _script_tests import SCRIPT_TESTS

collect_ignore = list(SCRIPT_TESTS)
