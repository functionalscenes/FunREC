#!/usr/bin/env python3
"""Download the RealFun4D and OmniFun4D datasets and their test splits.

Needs only Python, so the data can be fetched without installing FunREC:

    python toolkit/download.py --sample
    python toolkit/download.py --dataset realfun4d --output_dir data
    python toolkit/download.py --dataset omnifun4d --output_dir data
    python toolkit/download.py --dataset realfun4d --output_dir data --scenes 04da820a68
    python toolkit/download.py --dataset realfun4d --list
    python toolkit/download.py --splits

Each scene is one tar on the server. It is downloaded, checked against the server's
SHA256SUMS, unpacked to <output_dir>/<dataset>/<scene_id>/ and deleted. An interrupted
download continues where it stopped when the same command is run again, and finished scenes
are skipped.

--splits writes the test splits, realfun4d_test.json and omnifun4d_test.json, to
<output_dir>/splits/. They list the interactions that the evaluation scores.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import shutil
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

BASE_URL = "https://cvg-data.inf.ethz.ch/funrec"
DATASETS = {"realfun4d": "RealFun4D", "omnifun4d": "OmniFun4D"}

SPLITS = [f"{dataset}_test.json" for dataset in DATASETS]
SAMPLE = ("realfun4d", "89e5194e49")  # one scene to try FunREC on, with three drawers and a door

CHUNK = 1 << 20
TIMEOUT = 60        # seconds without any data before a connection counts as dropped
MAX_FAILURES = 8    # dropped connections in a row, without new data, before giving up
RETRY_WAIT = 2.0    # seconds before the first retry; doubles up to RETRY_WAIT_MAX
RETRY_WAIT_MAX = 60.0

CONNECTION_ERRORS = (urllib.error.URLError, http.client.HTTPException, OSError)


class DownloadError(Exception):
    """A problem to report to the user without a traceback."""


class Interrupted(Exception):
    """Ctrl-C was pressed; raised inside the download threads."""


def gigabytes(size: float) -> str:
    return f"{size / 1e9:.1f} GB"


def describe(error: Exception) -> str:
    return str(getattr(error, "reason", None) or error) or type(error).__name__


class Progress:
    """Counts the downloaded bytes of all threads and prints a status line."""

    def __init__(self, sizes: dict[str, int]):
        self.total = sum(sizes.values())
        self.scenes = len(sizes)
        self.have = dict.fromkeys(sizes, 0)   # bytes of each scene on disk
        self.received = 0                     # bytes transferred in this run
        self.finished = 0
        self.start = time.monotonic()
        self.last = 0.0
        self.terminal = sys.stderr.isatty()
        self.lock = threading.Lock()

    def update(self, scene: str, have: int, received: int = 0) -> None:
        with self.lock:
            self.have[scene] = have
            self.received += received
            now = time.monotonic()
            if now - self.last >= (0.5 if self.terminal else 30):
                self.last = now
                self._status(now)

    def _status(self, now: float) -> None:
        have = sum(self.have.values())
        speed = self.received / max(now - self.start, 1e-6)
        line = (f"{gigabytes(have)} / {gigabytes(self.total)}, "
                f"{self.finished}/{self.scenes} scenes, {speed / 1e6:.1f} MB/s")
        if speed > 0:
            minutes = round((self.total - have) / speed / 60)
            line += f", {minutes // 60}h{minutes % 60:02d}m left"
        print(f"\r\033[K{line}" if self.terminal else line,
              end="" if self.terminal else "\n", file=sys.stderr, flush=True)

    def message(self, text: str) -> None:
        with self.lock:
            print(f"\r\033[K{text}" if self.terminal else text, file=sys.stderr, flush=True)

    def finish(self, scene: str) -> None:
        with self.lock:
            self.finished += 1
            count = self.finished
        self.message(f"{scene} done ({count}/{self.scenes})")


def with_retries(action, stop: threading.Event):
    """Calls `action` until it returns, waiting longer after each connection error in a row.

    `action` gets a function to call when it receives data, which resets the count.
    """
    failures = 0

    def received_data():
        nonlocal failures
        failures = 0

    while True:
        try:
            return action(received_data)
        except urllib.error.HTTPError as error:
            if error.code < 500 and error.code not in (408, 429):
                raise DownloadError(f"{error.url}: HTTP {error.code} {error.reason}") from None
            reason = error
        except CONNECTION_ERRORS as error:
            reason = error
        failures += 1
        if failures >= MAX_FAILURES:
            raise DownloadError(f"connection failed {failures} times in a row: {describe(reason)}")
        if stop.wait(min(RETRY_WAIT * 2 ** (failures - 1), RETRY_WAIT_MAX)):
            raise Interrupted


def read_checksums(url: str, stop: threading.Event) -> dict[str, str]:
    """Scene ID -> SHA-256 of its tar, for every scene of the dataset on the server."""

    def action(_):
        with urllib.request.urlopen(f"{url}/SHA256SUMS", timeout=TIMEOUT) as response:
            return response.read().decode()

    entries = re.findall(r"^([0-9a-f]{64}) [ *]([\w-]+)\.tar$", with_retries(action, stop), re.M)
    if not entries:
        raise DownloadError(f"{url}/SHA256SUMS lists no scenes")
    return {scene: digest for digest, scene in entries}


def read_size(url: str, stop: threading.Event) -> int:
    def action(_):
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return int(response.headers["Content-Length"])

    return with_retries(action, stop)


def fetch(url: str, path: Path, size: int, on_data, stop: threading.Event) -> None:
    """Downloads `url` to `path`, continuing after the bytes that are already there."""

    def action(received_data):
        have = path.stat().st_size if path.exists() else 0
        if have > size:
            path.unlink()
            have = 0
        on_data(have, 0)
        if have == size:
            return
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            if response.status != 206:  # the server sends the whole file
                have = 0
            try:
                file = path.open("ab" if have else "wb")
            except OSError as error:
                raise DownloadError(f"cannot write {path}: {error.strerror}") from None
            with file:
                while chunk := response.read1(CHUNK):
                    if stop.is_set():
                        raise Interrupted
                    try:
                        file.write(chunk)
                    except OSError as error:
                        raise DownloadError(f"cannot write {path}: {error.strerror}") from None
                    have += len(chunk)
                    received_data()
                    on_data(have, len(chunk))
        if have < size:
            raise ConnectionError("the connection closed early")

    with_retries(action, stop)


def sha256(path: Path, stop: threading.Event) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK):
            if stop.is_set():
                raise Interrupted
            digest.update(chunk)
    return digest.hexdigest()


def unpack(tar_path: Path, scene: str, work: Path, target: Path, stop: threading.Event) -> None:
    """Unpacks next to the tar and moves the folder to `target` only when it is complete."""
    unpacked = work / scene
    shutil.rmtree(unpacked, ignore_errors=True)
    try:
        with tarfile.open(tar_path) as tar:
            for member in tar:
                if stop.is_set():
                    raise Interrupted
                parts = PurePosixPath(member.name).parts
                if not parts or parts[0] != scene or ".." in parts:
                    raise DownloadError(f"unexpected path in the tar: {member.name}")
                tar.extract(member, work, filter="data")
        unpacked.rename(target)
    except (tarfile.TarError, OSError) as error:
        raise DownloadError(f"cannot unpack {tar_path.name}: {error}") from None
    finally:
        shutil.rmtree(unpacked, ignore_errors=True)


def download_scene(url: str, scene: str, digest: str, size: int, root: Path, keep_tar: bool,
                   progress: Progress, stop: threading.Event) -> None:
    work = root / ".download"
    tar_path = work / f"{scene}.tar"
    for attempt in (1, 2):
        fetch(f"{url}/{scene}.tar", tar_path, size,
              lambda have, received: progress.update(scene, have, received), stop)
        if sha256(tar_path, stop) == digest:
            break
        tar_path.unlink()
        if attempt == 2:
            raise DownloadError("the checksum is still wrong after downloading the tar twice")
        progress.message(f"{scene}: wrong checksum, downloading it again")
    unpack(tar_path, scene, work, root / scene, stop)
    if keep_tar:
        tar_path.replace(root / tar_path.name)
    else:
        tar_path.unlink()
    progress.finish(scene)


def check_space(root: Path, sizes: dict[str, int], workers: int, keep_tars: bool) -> None:
    """The images do not compress, so an unpacked scene takes about as much space as its tar."""
    work = root / ".download"
    partial = sum(path.stat().st_size for scene in sizes if (path := work / f"{scene}.tar").exists())
    total = sum(sizes.values())
    tars = total if keep_tars else sum(sorted(sizes.values())[-workers:])
    needed = total + tars - partial
    free = shutil.disk_usage(root).free
    if free < needed:
        raise DownloadError(f"not enough disk space in {root}: about {gigabytes(needed)} needed, "
                            f"{gigabytes(free)} free")


def download(args: argparse.Namespace, stop: threading.Event) -> int:
    name = DATASETS[args.dataset]
    url = f"{args.base_url.rstrip('/')}/{name}"
    checksums = read_checksums(url, stop)
    scenes = list(dict.fromkeys(args.scenes or checksums))
    if unknown := [scene for scene in scenes if scene not in checksums]:
        raise DownloadError(f"not in {name}: {' '.join(unknown)} (--list shows the scenes)")

    root = Path(args.output_dir) / name
    missing = scenes if args.list else [scene for scene in scenes if not (root / scene).is_dir()]
    with ThreadPoolExecutor(8) as pool:
        sizes = dict(zip(missing, pool.map(lambda s: read_size(f"{url}/{s}.tar", stop), missing)))

    if args.list:
        for scene, size in sizes.items():
            print(f"{scene}  {size / 1e9:5.2f} GB")
        print(f"{len(sizes)} scenes, {gigabytes(sum(sizes.values()))}")
        return 0
    if skipped := len(scenes) - len(missing):
        print(f"{skipped} scenes are already in {root}", file=sys.stderr)
    if not missing:
        return 0

    work = root / ".download"
    work.mkdir(parents=True, exist_ok=True)
    check_space(root, sizes, args.workers, args.keep_tars)
    print(f"Downloading {len(missing)} scenes ({gigabytes(sum(sizes.values()))}) to {root}",
          file=sys.stderr)

    progress = Progress(sizes)
    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(download_scene, url, scene, checksums[scene], sizes[scene], root,
                        args.keep_tars, progress, stop): scene
            for scene in missing
        }
        try:
            for future in as_completed(futures):
                try:
                    future.result()
                except DownloadError as error:
                    failed.append(futures[future])
                    progress.message(f"{futures[future]} FAILED: {error}")
        except BaseException:
            stop.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    if failed:
        raise DownloadError(f"{len(failed)} of {len(missing)} scenes failed: "
                            f"{' '.join(sorted(failed))}. Run the same command again to retry.")
    if not any(work.iterdir()):  # otherwise it holds partial downloads of other scenes
        work.rmdir()
    print(f"{name}: all {len(scenes)} requested scenes are in {root}", file=sys.stderr)
    return 0


def download_splits(args: argparse.Namespace, stop: threading.Event) -> int:
    root = Path(args.output_dir) / "splits"
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise DownloadError(f"cannot create {root}: {error.strerror}") from None
    for name in SPLITS:
        url = f"{args.base_url.rstrip('/')}/splits/{name}"

        def action(_):
            with urllib.request.urlopen(url, timeout=TIMEOUT) as response:
                return response.read()

        data = with_retries(action, stop)
        try:
            interactions = json.loads(data)
        except ValueError:
            raise DownloadError(f"{url} is not a JSON file") from None
        path = root / name
        try:
            path.write_bytes(data)
        except OSError as error:
            raise DownloadError(f"cannot write {path}: {error.strerror}") from None
        print(f"{path}: {len(interactions)} interactions", file=sys.stderr)
    return 0


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise ValueError
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--dataset", choices=DATASETS)
    what.add_argument("--sample", action="store_true",
                      help=f"one scene to try FunREC on: {SAMPLE[1]} of {DATASETS[SAMPLE[0]]}")
    what.add_argument("--splits", action="store_true",
                      help="the test splits of both datasets, to <output_dir>/splits/")
    parser.add_argument("--output_dir", default="data",
                        help="where the dataset folder is created (default: data)")
    parser.add_argument("--scenes", nargs="+", metavar="SCENE_ID",
                        help="only these scenes (default: all)")
    parser.add_argument("--list", action="store_true",
                        help="print the scenes and their sizes, download nothing")
    parser.add_argument("--keep_tars", action="store_true",
                        help="keep each tar next to its scene folder (needs twice the space)")
    parser.add_argument("--workers", type=positive_int, default=4,
                        help="scenes downloaded at the same time (default: 4)")
    parser.add_argument("--base_url", default=BASE_URL, help="server folder that holds the datasets")
    args = parser.parse_args(argv)
    if args.splits and (args.scenes or args.list):
        parser.error("--splits downloads the split files only and cannot be combined with --scenes or --list")
    if args.sample:
        if args.scenes:
            parser.error("--sample is a single scene and cannot be combined with --scenes")
        args.dataset, args.scenes = SAMPLE[0], [SAMPLE[1]]

    stop = threading.Event()
    try:
        if not hasattr(tarfile, "data_filter"):
            raise DownloadError("this Python is too old to unpack tars safely; use 3.12 or newer")
        return download_splits(args, stop) if args.splits else download(args, stop)
    except DownloadError as error:
        print(f"\nError: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        stop.set()
        print("\nStopped. Run the same command again to continue.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
