"""Download recordings from OpenNeuro's public storage and check them against the clone.

    python -m eegdatasets.campbell.download --subjects sub-001 sub-002
    python -m eegdatasets.campbell.download --all                  # about 8.3 GB
"""

import argparse
import hashlib
import re
import urllib.request

from eegdatasets.campbell import config

URL = "https://s3.amazonaws.com/openneuro.org/ds004595/"


def recording_files(subject: str) -> list[str]:
    """Paths of one recording, relative to the dataset root."""
    stem = f"{subject}/eeg/{subject}_task-{config.TASK}_eeg"
    return [f"{stem}.set", f"{stem}.fdt"]


def pointer(path: str) -> tuple[int, str]:
    """(size in bytes, SHA-256) stored in the git-annex pointer of a file."""
    text = (config.BIDS_DIR / path).read_bytes()[:500].decode(errors="replace")
    match = re.search(r"SHA256E-s(\d+)--([0-9a-f]{64})", text)
    if not match:
        raise ValueError(f"{config.BIDS_DIR / path} is not a git-annex pointer")
    return int(match[1]), match[2]


def expected_size(path: str) -> int:
    return pointer(path)[0]


def download(path: str) -> None:
    size, checksum = pointer(path)
    target = config.RAW_DIR / path
    if target.exists() and target.stat().st_size == size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(URL + path, timeout=60) as response, open(part, "wb") as file:
        while chunk := response.read(1 << 20):
            file.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != checksum:
        part.unlink()
        raise RuntimeError(f"{path}: checksum differs from the clone")
    part.replace(target)


def main() -> None:
    from eegdatasets.campbell.events import participants

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--subjects", nargs="+")
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()
    for subject in participants().index if args.all else args.subjects:
        for path in recording_files(subject):
            download(path)
        print(f"{subject}: downloaded", flush=True)


if __name__ == "__main__":
    main()
