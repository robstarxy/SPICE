"""Run the pipeline per subject; finished stages are skipped unless --force is given.

    python run_all.py                          # all complete subjects
    python run_all.py --subjects NAC01         # one subject
    python run_all.py --stages epoch qc --force
    python run_all.py --jobs 3                 # three subjects at a time
"""

import argparse
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import mne

import clean
import config
import epoch
import events
import ica
import leakage
import qc

STAGES = {"events": events.run, "clean": clean.run, "ica": ica.run,
          "epoch": epoch.run, "leakage": leakage.run, "qc": qc.run}


def run_subject(subject: str, stages: list[str], force: bool) -> tuple[str, str] | None:
    """Run the requested stages of one subject. Returns (subject, failed stage) or None."""
    mne.set_log_level("WARNING")
    for name, stage in STAGES.items():
        if name not in stages:
            continue
        if not force and (config.OUTPUT_DIR / subject / f"log_{name}.json").exists():
            continue
        start = time.time()
        try:
            stage(subject)
        except Exception:
            traceback.print_exc()
            return subject, name
        print(f"{subject} {name}: done in {time.time() - start:.0f} s", flush=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subjects", nargs="+", help="default: every complete recording")
    parser.add_argument("--stages", nargs="+", choices=list(STAGES), default=list(STAGES))
    parser.add_argument("--force", action="store_true", help="rerun finished stages")
    parser.add_argument("--jobs", type=int, default=1, help="subjects in parallel (about 2 GB RAM each)")
    args = parser.parse_args()

    complete, incomplete = events.find_subjects()
    for subject, reason in incomplete.items():
        print(f"skipping {subject}: {reason}")
    subjects = args.subjects or complete

    worker = partial(run_subject, stages=args.stages, force=args.force)
    if args.jobs == 1:
        results = [worker(subject) for subject in subjects]
    else:
        # Child processes inherit these: share the cores instead of oversubscribing them
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[variable] = str(max(os.cpu_count() // args.jobs, 1))
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(worker, subjects))
    failed = [result for result in results if result]

    if "qc" in args.stages:
        qc.summarise(complete)
    print(f"failed: {failed}" if failed else "all requested stages finished")


if __name__ == "__main__":
    main()
