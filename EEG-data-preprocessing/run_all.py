"""Run the pipeline per subject; finished stages are skipped unless --force is given.

    python run_all.py --dataset naveilhan                              # all complete subjects
    python run_all.py --dataset naveilhan --subjects 003_S_SAM003      # one subject
    python run_all.py --dataset naveilhan --stages epoch qc --force
    python run_all.py --dataset naveilhan --jobs 3                     # three subjects at a time
"""

import argparse
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import mne

from eegprep import clean, epoch, ica, leakage, qc, study, trials

STAGES = {"events": trials.run, "clean": clean.run, "ica": ica.run,
          "epoch": epoch.run, "leakage": leakage.run, "qc": qc.run}


def run_subject(subject: str, dataset: str, stages: list[str], force: bool) -> tuple[str, str] | None:
    """Run the requested stages of one subject. Returns (subject, failed stage) or None."""
    mne.set_log_level("WARNING")
    loaded = study.load(dataset)  # by name: each worker process imports its own
    for name, stage in STAGES.items():
        if name not in stages:
            continue
        if not force and loaded.settings.log_path(subject, name).exists():
            continue
        start = time.time()
        try:
            stage(loaded, subject)
        except Exception:
            traceback.print_exc()
            return subject, name
        print(f"{subject} {name}: done in {time.time() - start:.0f} s", flush=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=study.available())
    parser.add_argument("--subjects", nargs="+", help="default: every complete recording")
    parser.add_argument("--stages", nargs="+", choices=list(STAGES), default=list(STAGES))
    parser.add_argument("--force", action="store_true", help="rerun finished stages")
    parser.add_argument("--jobs", type=int, default=1, help="subjects in parallel (about 2 GB RAM each)")
    args = parser.parse_args()

    loaded = study.load(args.dataset)
    complete, incomplete = loaded.find_subjects()
    for subject, reason in incomplete.items():
        print(f"skipping {subject}: {reason}")
    subjects = args.subjects or complete

    worker = partial(run_subject, dataset=args.dataset, stages=args.stages, force=args.force)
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
        qc.summarise(loaded, complete)
    print(f"failed: {failed}" if failed else "all requested stages finished")


if __name__ == "__main__":
    main()
