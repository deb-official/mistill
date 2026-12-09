#!/usr/bin/env python3
"""Fetches the Qwen3 tokenizer the paper used into a folder and checks the sha256 of every file.

The files are those of Qwen/Qwen3-14B (the teacher) at the revision the paper's model table pins; Qwen3-4B and
Qwen3-1.7B share the tokenizer. The tests that need a real tokenizer read the folder from BCB_TOK. A file already in the
folder with the right sha256 is not fetched again, so a cached folder costs nothing.

Usage: python scripts/ci/fetch_tokenizer.py <dir>          (standard library only)
"""
import hashlib
import http.client
import sys
import time
import urllib.request
from pathlib import Path

REPO = "Qwen/Qwen3-14B"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
FILES = {                                                       # sha256 of each file at REVISION
    "config.json": "e73c3664ca09b10a673fef0c22e8a6b456201d49bd4713c9691f775720e8857a",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
URL = "https://huggingface.co/{repo}/resolve/{revision}/{name}"
ATTEMPTS = 4


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name, dest, want):
    """Downloads one file, retrying a failed or truncated transfer and a wrong sha256; writes only verified bytes."""
    url = URL.format(repo=REPO, revision=REVISION, name=name)
    request = urllib.request.Request(url, headers={"User-Agent": "mistill-tests"})
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            got = hashlib.sha256(data).hexdigest()
            if got == want:
                break
            error = f"sha256 {got} is not the pinned {want}"
        except (OSError, http.client.HTTPException) as e:     # HTTPException: e.g. IncompleteRead, a truncated body
            error = e
        if attempt == ATTEMPTS:
            raise SystemExit(f"{name}: could not fetch {url}: {error}")
        time.sleep(5 * attempt)
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(data)
    part.replace(dest)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1]).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    fetched = 0
    for name, want in FILES.items():
        dest = folder / name
        if dest.is_file() and sha256(dest) == want:
            continue
        fetch(name, dest, want)
        fetched += 1
        got = sha256(dest)
        if got != want:
            dest.unlink()
            raise SystemExit(f"{name}: sha256 {got} is not the pinned {want}")
    print(f"{REPO}@{REVISION[:12]} tokenizer in {folder}: {len(FILES)} files verified, {fetched} fetched")


if __name__ == "__main__":
    main()
