# Two tests are scripts rather than pytest modules: run them as `python tests/<file>.py` (their docstrings give the
# command; test_targets_model.py takes a tokenizer path and a work folder). pytest must not import them: importing
# runs their checks at collection, where test_targets_model.py would read pytest's own arguments as its inputs.
collect_ignore = ["test_keymask.py", "test_targets_model.py"]
