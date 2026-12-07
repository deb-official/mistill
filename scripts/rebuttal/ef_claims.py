"""Slot claims for several ef_intervene_generate.py workers sharing one output directory (DT-004 B1, 2026-10-23).

A slot is (arm dir, condition, case). A worker started with --claim, just before generating a slot, (1) skips it when all n
generation files already exist (another worker finished it after this worker built its to-do list) and (2) creates
`<out>/.claims/<arm>__<cond>__<case>.claim` with O_CREAT | O_EXCL -- only one process can succeed -- and skips the slot when the
claim is held. A claim older than `stale_s` (default 45 min; one slot takes 7-20 min) is taken over: the stale file is renamed to a
unique tombstone first (rename is atomic, so exactly one taker wins) and then re-created exclusively. The claim is removed after
the slot's files are written. `merge_json` updates a shared JSON file under an fcntl lock and replaces it atomically, so workers
writing selection.json no longer overwrite each other's per-case entries. Standard library only (tests run without torch)."""
import fcntl, json, os, socket, time
from pathlib import Path


def slot_files(out, arm_dir, cond, cid, n_samples):
    g = Path(out) / arm_dir / cond / "generations"
    return [g / f"{cid}__s{k}.txt" for k in range(n_samples)]


def slot_done(out, arm_dir, cond, cid, n_samples):
    """All n files present, read through a fresh directory listing (READDIR revalidates the directory on NFS; `exists()` can hit a
    cached negative lookup for up to a minute after another node created the file -- 2026-10-24, one B1 slot regenerated that way)."""
    g = Path(out) / arm_dir / cond / "generations"
    try:
        names = set(os.listdir(g))
    except FileNotFoundError:
        return False
    return all(p.name in names for p in slot_files(out, arm_dir, cond, cid, n_samples))


def claim_path(out, arm_dir, cond, cid):
    return Path(out) / ".claims" / f"{arm_dir.replace('/', '__')}__{cond}__{cid}.claim"


def owner_tag():
    return f"{socket.gethostname()}:{os.getpid()}:{os.environ.get('SLURM_JOB_ID', '-')}"


def _create(path, owner):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps({"owner": owner, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    return True


def try_claim(path, owner=None, stale_s=2700):
    """True when this process now holds the claim; False when another live claim holds it."""
    owner = owner or owner_tag()
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return _create(path, owner)
    except FileExistsError:
        pass
    try:
        age = time.time() - path.stat().st_mtime
    except FileNotFoundError:                                   # released between our attempts: try once more
        try:
            return _create(path, owner)
        except FileExistsError:
            return False
    if age <= stale_s or _is_done(path):
        return False                                            # a live claim, or a done marker (never taken over)
    tomb = path.with_name(path.name + f".stale.{owner.replace(':', '_')}.{time.time():.0f}")
    try:
        os.rename(path, tomb)                                   # exactly one taker wins the rename
    except FileNotFoundError:
        return False
    try:
        return _create(path, owner)
    except FileExistsError:
        return False


def _is_done(path):
    try:
        return bool(json.loads(Path(path).read_text() or "{}").get("done"))
    except (OSError, ValueError):
        return False


def mark_done(path, owner=None):
    """Keep the claim as a permanent done marker instead of releasing it: a later worker's O_CREAT | O_EXCL fails at the server
    whatever its NFS client caches, so a finished slot is never generated twice."""
    tmp = Path(path).with_name(Path(path).name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps({"owner": owner or owner_tag(), "done": True, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    os.replace(tmp, path)


def touch_claim(path):
    try:
        os.utime(path, None)
        return True
    except FileNotFoundError:
        return False


def release(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def merge_json(path, update):
    """Read `path` (or {}), apply `update(dict) -> dict` under an exclusive lock, replace the file atomically."""
    path = Path(path)
    lock = path.with_name(path.name + ".lock")
    with open(lock, "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            try:
                cur = json.loads(path.read_text())
            except (FileNotFoundError, ValueError):
                cur = {}
            new = update(cur)
            tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
            tmp.write_text(json.dumps(new, indent=1))
            os.replace(tmp, path)
            return new
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def merge_cases(selection):
    """An `update` for merge_json: keep the file's per-case entries, add / overwrite this process's, keep this process's header."""
    def upd(cur):
        cases = dict(cur.get("cases", {}))
        for cid, conds in selection.get("cases", {}).items():
            cases.setdefault(cid, {}).update(conds)
        return {**selection, "cases": cases}
    return upd


def append_lines(path, lines):
    """Append text lines under an fcntl lock on `path.lock` (NFS v3 appends from several nodes are not atomic; the lock goes to
    the server through NLM, and opening after the lock gives close-to-open consistency), then flush + fsync before releasing."""
    path = Path(path)
    lock = path.with_name(path.name + ".lock")
    with open(lock, "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            with open(path, "a") as f:
                f.write("".join(lines)); f.flush(); os.fsync(f.fileno())
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)
