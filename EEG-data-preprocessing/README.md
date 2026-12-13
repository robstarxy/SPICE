# EEG preprocessing for EEGNet + RNN

Preprocesses the four-armed restless bandit EEG of Naveilhan et al. (2026) in
`../mjhn7-osfstorage-archive/Raw_data`.

## Setup (PowerShell, from the project root)

    python -m venv EEG-data-preprocessing\.venv
    EEG-data-preprocessing\.venv\Scripts\python.exe -m pip install -r EEG-data-preprocessing\requirements.txt

## Run (from this folder)

    .venv\Scripts\python.exe run_all.py                        # all complete subjects
    .venv\Scripts\python.exe run_all.py --subjects NAC01       # one subject
    .venv\Scripts\python.exe run_all.py --stages epoch qc --force
    .venv\Scripts\python.exe run_all.py --jobs 3             # three subjects at a time (~2 GB RAM each)

Finished stages are skipped unless `--force` is given. After forcing an early
stage, force the later ones too.

## Stages

| Stage | Script | Writes to `output/<subject>/` |
| --- | --- | --- |
| events | `events.py` | `trials.csv` |
| clean | `clean.py` | `clean_raw.fif` |
| ica | `ica.py` | `brain_raw.fif`, `artifact_raw.fif`, `solution-ica.fif`, `ica_labels.csv` |
| epoch | `epoch.py` | `epochs_feedback_brain.npz`, `epochs_feedback_artifact.npz`, `epochs_choice_brain.npz` |
| leakage | `leakage.py` | `log_leakage.json` |
| qc | `qc.py` | `erp.npz`, `erp.png`, and `output/qc_summary.csv`, `output/erp_grand_average.png` |

Parameters are in `config.py`. `dataset.py` loads a subject for training and
needs only numpy and pandas, so it also runs in the SPICE environment.

`brain` = brain components only (main analysis). `artifact` = only eye, heart and
muscle components removed (sensitivity analysis).

## Using the data

- Feedback-locked EEG of trial t may predict the choice of trial t+1, never that of trial t.
- Choice-locked epochs contain the response. Do not use them to predict that choice.
- Split by block or by subject only.

## Differences from Naveilhan et al.

| Step | Paper | Here |
| --- | --- | --- |
| Artifact segments | visual inspection, removed | automatic marking, kept and flagged (`eeg_missing`) |
| Line noise | Zapline-plus | `meegkit` iterative Zapline |
| Bad channels | BeMoBIL detection | `pyprep` RANSAC with the paper's thresholds |
| ICA | AMICA with sample rejection | extended Picard; 1 s windows above 500 uV left out of the fit |
| Dipole fit | DipFit | left out |
| Model input | - | 128 Hz, -200 to +800 ms |

Manual marks can be added per subject in `annotations/<subject>.txt` (MNE
annotation format, descriptions starting with `BAD_manual`, times in seconds from
the start of `clean_raw.fif`), followed by `--stages clean ica epoch leakage qc --force`.

## Leakage checks

The chosen box is highlighted before feedback, so decoding the current choice
from the EEG above chance is expected. What matters is the next-choice test: the
gain over a behaviour-only model. A gain from the EOG channel points to gaze
leakage; a gain from the EEG alone may be a real neural signal.

## Known gaps in the archive

- Incomplete recordings are skipped (listed at the start of each run).
- No ADHD/control labels are included.
- Marker `0` precedes every named marker by about 32 ms and is not documented.
  The named markers are used.
