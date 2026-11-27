"""Download the AxonLabs face anti-spoofing dataset from Kaggle into datasets/axondata/ (git-ignored).

    KAGGLE_API_TOKEN=... uv run python scripts/download_axondata.py

Resumable: finished files are skipped and partial ones continue where they stopped, so just run it again after an
interruption. Licence: CC BY-NC 4.0, non-commercial use only.
"""

import asyncio
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

DATASET = "axondata/face-anti-spoofing-dataset"
API = "https://www.kaggle.com/api/v1/datasets"
DEST = Path(__file__).resolve().parents[1] / "datasets" / "axondata"
CONCURRENCY = 3  # the link is the bottleneck; a few parallel files help only if Kaggle throttles per connection


def list_files(token):
    """[(name, size)] of every file in the dataset, following Kaggle's pagination."""
    files, page = [], None
    while True:
        url = f"{API}/list/{DATASET}" + (f"?pageToken={urllib.parse.quote(page)}" if page else "")
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.load(response)
        files += [(f["name"], f["totalBytes"]) for f in data["datasetFiles"]]
        if not data.get("hasNextPageToken"):
            return files
        page = data["nextPageToken"]


def local_path(name):
    # Kaggle names have stray spaces around folder names ("3D_paper_mask /133.mp4")
    return DEST.joinpath(*(part.strip() for part in name.split("/")))


async def download(name, size, token, limit, progress):
    out = local_path(name)
    if out.exists() and out.stat().st_size == size:
        progress["have"] += 1
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > size:
        out.unlink()  # can't resume a file that's larger than the original
    async with limit:
        # %2F-encoded path = single-file download; -L follows the redirect to signed storage (curl drops the
        # Authorization header for the other host); -C - resumes a partial file
        process = await asyncio.create_subprocess_exec(
            "curl",
            "-sS",
            "-L",
            "-C",
            "-",
            "--retry",
            "5",
            "--retry-delay",
            "10",
            "-H",
            f"Authorization: Bearer {token}",
            "-o",
            str(out),
            f"{API}/download/{DATASET}/{urllib.parse.quote(name, safe='')}",
        )
        await process.wait()
    ok = out.exists() and out.stat().st_size == size
    progress["ok" if ok else "failed"] += 1
    done = progress["have"] + progress["ok"] + progress["failed"]
    print(
        f"[{done}/{progress['total']}] {'ok    ' if ok else 'FAILED'} {out.relative_to(DEST)} ({size / 1e6:.1f} MB)",
        flush=True,
    )
    return ok


async def main():
    token = os.environ.get("KAGGLE_API_TOKEN")
    if not token:
        sys.exit("set KAGGLE_API_TOKEN (kaggle.com -> Settings -> API)")
    files = list_files(token)
    total_bytes = sum(size for _, size in files)
    print(f"{len(files)} files, {total_bytes / 1e9:.2f} GB -> {DEST}", flush=True)
    progress = {"total": len(files), "have": 0, "ok": 0, "failed": 0}
    limit = asyncio.Semaphore(CONCURRENCY)
    results = await asyncio.gather(*(download(name, size, token, limit, progress) for name, size in files))
    print(
        f"done: {progress['ok']} downloaded, {progress['have']} already present, {progress['failed']} failed",
        flush=True,
    )
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
