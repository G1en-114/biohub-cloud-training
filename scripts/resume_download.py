#!/usr/bin/env python3
"""Parallel-resume downloader for the BioHub competition archive.

Downloads the remaining bytes of ``--archive`` from a resumable signed URL
using several parallel Range requests, then appends the parts in order.
Bytes already present in the archive are never re-downloaded.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import urllib.error
import urllib.request


def _read_chunk(resp, chunk_size: int = 1 << 20):
    return resp.read(chunk_size)


def download_part(
    url: str,
    part_index: int,
    part_start: int,
    part_end: int,
    part_path: Path,
    max_retries: int = 20,
) -> int:
    """Download one disjoint byte range into ``part_path`` with resume."""
    existing = part_path.stat().st_size if part_path.exists() else 0
    target = part_end - part_start + 1
    if existing >= target:
        return part_index

    range_start = part_start + existing
    attempt = 0
    while True:
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={range_start}-{part_end}"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp, open(
                part_path, "ab" if existing else "wb"
            ) as fh:
                while True:
                    chunk = _read_chunk(resp)
                    if not chunk:
                        break
                    fh.write(chunk)

            current = part_path.stat().st_size
            if current >= target:
                return part_index
            # Server returned fewer bytes than requested (should not happen
            # with a well-formed Range response); retry from where we are.
            existing = current
            range_start = part_start + existing
            continue
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            attempt += 1
            if attempt > max_retries:
                raise
            wait = min(60, 5 * attempt)
            print(f"[part {part_index}] error ({exc}); retry {attempt} in {wait}s", flush=True)
            time.sleep(wait)
            existing = part_path.stat().st_size if part_path.exists() else 0
            range_start = part_start + existing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Resumable signed GCS/Kaggle URL")
    parser.add_argument("--archive", required=True, help="Path to the archive file being resumed")
    parser.add_argument("--total", type=int, default=87_393_127_165, help="Expected total bytes")
    parser.add_argument("--parts", type=int, default=8, help="Number of parallel Range workers")
    parser.add_argument("--workdir", default=None, help="Directory for temporary part files")
    args = parser.parse_args()

    archive = Path(args.archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(args.workdir) if args.workdir else archive.parent / ".resume_parts"
    workdir.mkdir(parents=True, exist_ok=True)

    current = archive.stat().st_size if archive.exists() else 0
    remaining = args.total - current
    if remaining <= 0:
        print(f"Archive already complete ({current}/{args.total} bytes).", flush=True)
        return

    print(
        f"Resuming {current}/{args.total} bytes; downloading {remaining} bytes "
        f"with {args.parts} workers",
        flush=True,
    )

    chunk = (remaining + args.parts - 1) // args.parts
    jobs = []
    for i in range(args.parts):
        part_start = current + i * chunk
        part_end = min(current + (i + 1) * chunk - 1, args.total - 1)
        if part_start > part_end:
            break
        jobs.append((i, part_start, part_end, workdir / f"part_{i:03d}"))

    started = time.time()
    last_report = started
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=args.parts) as pool:
        futures = {
            pool.submit(download_part, args.url, i, ps, pe, pp): i
            for i, ps, pe, pp in jobs
        }
        completed = 0
        for future in as_completed(futures):
            i = futures[future]
            future.result()  # raises on failure
            completed += 1
            print(f"[part {i}] done ({completed}/{len(jobs)})", flush=True)

    # Append parts in order.
    print("Appending parts to archive...", flush=True)
    with open(archive, "ab") as dst:
        for i, _, _, pp in sorted(jobs):
            with open(pp, "rb") as src:
                shutil.copyfileobj(src, dst, length=1 << 20)

    shutil.rmtree(workdir)
    final = archive.stat().st_size
    if final != args.total:
        print(f"ERROR: final size {final} != expected {args.total}", file=sys.stderr)
        sys.exit(1)
    print(f"Download complete: {final} bytes in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
