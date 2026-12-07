"""The task registry (DT-004 E15 / PLAN §5.1): one object per task that names the decision-event kinds, the head-pool kinds
and the loss phases SEPARATELY and supplies the task-specific functions every script used to hard-wire to ICD coding --
prompt, spans, buckets, inventory / candidates, event extraction, the teacher's event spans, the answer parser, the scorer,
the generation-probe statistics, the knock-in donor rule and the A / B classifier. `icd` wraps the existing functions
unchanged (tests/test_task_icd_regression.py holds it to byte-identical outputs); `musique` is the second task
(PLAN/DT-004-ADAPTER-SPEC.md). Scripts take `--task icd|musique` (default icd). DT-005 (the next-task screen, development only):
`eurlex` and `wikiseealso` (one label-set adapter, tasks/labelset.py; `_v2` = each one's documented revision) and
`bigcodebench` (API selection with executable tests, tasks/bigcodebench.py). `eurlex_to_r1` / `bigcodebench_tci_r1`: the declared
revisions of the first-mention extractors after the A1 audit (record §6.5). DT-006 step 2: `codiesp` (CodiEsp-D, the clinical
events on a public Spanish corpus, tasks/codiesp.py; PLAN/DT-006-CODIESP.md §4)."""
from . import bigcodebench, codiesp, icd, labelset, musique

TASKS = {"icd": icd.TASK, "musique": musique.TASK, "eurlex": labelset.EURLEX, "eurlex_v2": labelset.EURLEX_V2, "eurlex_t": labelset.EURLEX_T, "eurlex_to": labelset.EURLEX_TO, "eurlex_to_r1": labelset.EURLEX_TO_R1, "wikiseealso": labelset.WIKI, "wikiseealso_v2": labelset.WIKI_V2, "bigcodebench": bigcodebench.TASK, "bigcodebench_v2": bigcodebench.TASK_V2, "bigcodebench_ci": bigcodebench.TASK_CI, "bigcodebench_t": bigcodebench.TASK_T, "bigcodebench_tci": bigcodebench.TASK_TCI, "bigcodebench_tci_r1": bigcodebench.TASK_TCI_R1, "codiesp": codiesp.TASK}
TASK_NAMES = tuple(TASKS)


def get_task(name):
    try:
        return TASKS[name]
    except KeyError:
        raise ValueError(f"unknown task {name!r}; one of {TASK_NAMES}") from None
