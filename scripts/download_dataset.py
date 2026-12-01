#!/usr/bin/env python3
"""Download the original LongMemEval dataset from Hugging Face into dataset/original/.

Usage:
    python3 scripts/download_dataset.py                 # longmemeval_s_cleaned.json (the one we use)
    python3 scripts/download_dataset.py --file longmemeval_oracle.json

Standard library only. Safe to re-run: a complete, verified file is skipped, and a partial
download is resumed. Paths are relative to this repo, not to the current directory.
"""
import argparse
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = "xiaowu0162/longmemeval-cleaned"
BASE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/main"
OUT_DIR = Path(__file__).resolve().parent.parent / "dataset" / "original"

# Reviewed copy that SCOPE.md refers to. Other files are downloaded but not checksum-pinned.
KNOWN = {
    "longmemeval_s_cleaned.json": {
        "size": 277383467,
        "sha256": "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    },
}
CHUNK = 1024 * 1024


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, total: int | None) -> None:
    """Download to dest, resuming from a partial file when the server allows it."""
    have = dest.stat().st_size if dest.exists() else 0
    headers = {"User-Agent": "python-urllib"}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)  # urllib follows the CDN redirect
    try:
        resp = urllib.request.urlopen(req)
    except urllib.error.HTTPError as e:
        if e.code == 416 and total and have == total:  # already complete
            return
        raise
    with resp:
        resumed = have > 0 and resp.status == 206
        mode = "ab" if resumed else "wb"
        done = have if resumed else 0
        if have and not resumed:
            print("  server did not honour resume, restarting from the beginning")
        with open(dest, mode) as f:
            while chunk := resp.read(CHUNK):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
                else:
                    print(f"\r  {done / 1e6:7.1f} MB", end="", flush=True)
    print()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default="longmemeval_s_cleaned.json",
                    help="file name inside the Hugging Face dataset repo")
    args = ap.parse_args()

    name = args.file
    known = KNOWN.get(name)
    dest = OUT_DIR / name
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if known and dest.exists() and dest.stat().st_size == known["size"] \
            and sha256_of(dest) == known["sha256"]:
        print(f"{dest} already downloaded and verified, nothing to do.")
        return 0

    url = f"{BASE_URL}/{name}"
    print(f"Downloading {url}\n        to {dest}")
    try:
        download(url, dest, known["size"] if known else None)
    except (urllib.error.URLError, OSError) as e:
        print(f"Download failed: {e}", file=sys.stderr)
        return 1

    size, digest = dest.stat().st_size, sha256_of(dest)
    print(f"size  : {size}")
    print(f"sha256: {digest}")
    (OUT_DIR / f"{name}.sha256").write_text(f"{digest}  {name}\n")

    if known and (size != known["size"] or digest != known["sha256"]):
        print("VERIFY FAILED: file is incomplete or differs from the reviewed copy.\n"
              "Delete it and run again, or check whether the dataset changed upstream.",
              file=sys.stderr)
        return 1
    print("OK: dataset verified." if known else "Downloaded (no pinned checksum for this file).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
