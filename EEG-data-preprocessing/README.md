# EEG preprocessing for EEGNet + RNN

Preprocesses bandit-task EEG into one epoch per trial. The stages are shared;
everything that belongs to one study is in `eegdatasets/<name>/`.

| Dataset | Task | Raw data |
| --- | --- | --- |
| `naveilhan` | four-armed restless bandit, Naveilhan et al. (2026) | `../mjhn7-osfstorage-archive/Set/Set` |
| `campbell` | three-armed bandit with alcohol and non-alcohol cues, Campbell et al. | `../campbell_2023_data/ds004595` (OpenNeuro ds004595) |

Settings and open problems of both are listed [below](#settings-per-dataset).

## Setup (PowerShell, from the project root)

    python -m venv EEG-data-preprocessing\.venv
    EEG-data-preprocessing\.venv\Scripts\python.exe -m pip install -r EEG-data-preprocessing\requirements.txt

## Run (from this folder)

    .venv\Scripts\python.exe run_all.py --dataset naveilhan                              # all complete subjects
    .venv\Scripts\python.exe run_all.py --dataset naveilhan --subjects 003_S_SAM003      # one subject
    .venv\Scripts\python.exe run_all.py --dataset naveilhan --stages epoch qc --force
    .venv\Scripts\python.exe run_all.py --dataset naveilhan --jobs 3                     # ~2 GB RAM each

Finished stages are skipped unless `--force` is given. After forcing an early
stage, force the later ones too.

## Campbell data

The git clone holds only pointers to the recordings. Download them into
`../campbell_2023_data/raw/` first; each file is checked against the clone.

    .venv\Scripts\python.exe -m eegdatasets.campbell.download --subjects sub-001
    .venv\Scripts\python.exe -m eegdatasets.campbell.download --all     # about 8.3 GB
    .venv\Scripts\python.exe run_all.py --dataset campbell

Subjects that are not downloaded are listed and skipped.

## Stages

| Stage | Script in `eegprep/` | Writes to `output/<dataset>/<subject>/` |
| --- | --- | --- |
| events | `trials.py` | `trials.csv` |
| clean | `clean.py` | `clean_raw.fif` |
| ica | `ica.py` | `<variant>_raw.fif`, `solution-ica.fif`, `ica_labels.csv` |
| epoch | `epoch.py` | `epochs_feedback_<variant>.npz`, `epochs_choice_<main variant>.npz` |
| leakage | `leakage.py` | `log_leakage.json` |
| qc | `qc.py` | `erp.npz`, `erp.png`, and in `output/<dataset>/`: `qc_summary.csv`, `erp_grand_average.png` |

`dataset.py` loads a subject for training, `load_subject("naveilhan", subject)`,
and needs only numpy and pandas, so it also runs in the SPICE environment.

## Variants

Each dataset lists the ICA reconstructions it writes; the first is the main one.

| Variant | Signal |
| --- | --- |
| `brain` | brain components only |
| `artifact` | eye, heart and muscle components removed |
| `brain_other` | brain and "other" components (`naveilhan` only, its main variant): the authors' bemobil setting, which removes eye, heart, muscle, line and channel noise |
| `blink` | components that ICLabel calls eye blink and that correlate with the EOG (at least 0.3) |

## Adding a dataset

Create `eegdatasets/<name>/` with

- `config.py`: `SETTINGS = Settings(name="<name>", ...)` (see `eegprep/settings.py`)
- `recording.py`: `find_subjects()` and `load_raw(subject)`
- `events.py`: `read_trials(subject)`

The required return values are described in `eegprep/study.py`.

## Using the data

- Feedback-locked EEG of trial t may predict the choice of trial t+1, never that of trial t.
- Choice-locked epochs contain the response. Do not use them to predict that choice.
- Split by block or by subject only.

## Manual marks

Add them per subject in `annotations/<dataset>/<subject>.txt` (MNE annotation
format, descriptions starting with `BAD_manual`, times in seconds from the start
of `clean_raw.fif`), followed by `--stages clean ica epoch leakage qc --force`.

## Leakage checks

The chosen option is shown before feedback, so decoding the current choice from
the EEG above chance is expected. What matters is the next-choice test: the gain
over a behaviour-only model. A gain from the EOG channel points to gaze leakage;
a gain from the EEG alone may be a real neural signal.

## Settings per dataset

| Setting | `naveilhan` | `campbell` |
| --- | --- | --- |
| Recording | already at 250 Hz, unfiltered | 500 Hz, recorded at 0.01-100 Hz |
| Channels used | 63 EEG (incl. M1, M2) + EOG | 59 scalp + recovered reference CPz; VEOG = above - below eye |
| Dropped channels | none | mastoids, EKG, audio, empty |
| Resampling before cleaning | none | to 250 Hz |
| Line noise | 50 Hz | 60 Hz |
| ICA fit band | 1.5-100 Hz | 1-100 Hz |
| ICLabel input | 100 Hz low-pass only | 1-100 Hz |
| Main ICA variant | `brain_other` | `blink` |
| Sensitivity variants | `brain`, `artifact` | none by default; add `brain` to `variants` |
| Final band-pass | 0.3-60 Hz | 0.1-20 Hz |
| Epoch around the event | -400 to 800 ms | -500 to 1000 ms |
| Baseline | -200 to 0 ms | -200 to 0 ms |
| EEGNet input | 128 Hz, -200 to 800 ms | 128 Hz, -200 to 800 ms |
| Options / payoff | 4 options, 0-100 | 3 options, win (1) or loss (0) |
| Blocks | from the event markers | fixed by the task: trials 1-80, 81-160, 161-240, 241-350 |

Shared by both: average reference, extended Picard ICA with 1 s windows above
500 uV left out of the fit, `pyprep` RANSAC bad channels, and automatic artifact
marking that flags trials instead of dropping them (see `eegprep/settings.py`).

## `naveilhan`

### Differences from the paper

| Step | Paper | Here |
| --- | --- | --- |
| Artifact segments | visual inspection in the paper; the authors' scripts remove ASR-flagged inter-event intervals (burst criterion 10, up to 5 %, on a 10-50 Hz copy) | automatic marking by median-channel peak-to-peak, kept and flagged (`eeg_missing`) |
| Line noise | Zapline-plus (finds the frequency, 50.02 Hz in sub-10) | frequency found in the data, then `meegkit` DSS components removed until the peak is at most 1.05 times its flanks (not `dss_line_iter`, which returned the data unchanged) |
| Bad channels | BeMoBIL detection (authors' config: correlation 0.8, 5 runs, flagged in at least half, at most 13 channels) | `pyprep` RANSAC with the same thresholds, 5 runs, at least 3 flags, at most 13 channels (ties may exceed it) |
| ICA | AMICA with sample rejection | extended Picard; 1 s windows above 500 uV left out of the fit |
| ICLabel input | unfiltered data (a 1.5 Hz high-pass made ICLabel call 25 of 60 components muscle in sub-10; unfiltered gives the authors' 14 brain, 38 other, 8 removed) | the same: only a 100 Hz low-pass |
| Dipole fit | DipFit (residual-variance threshold 100, so it rejects nothing) | left out |
| Component classes kept | ICLabel brain and other, by top class | main variant `brain_other`; the `brain` variant keeps brain only |
| Final band-pass | 0.3-60 Hz | 0.3-60 Hz |
| Model input | - | 128 Hz, -200 to +800 ms |

### Problems

- **Fewer subjects than the paper.** 36 recordings are complete, the paper reports
  50. `049` has no `.fdt` file and `051`, `054`, `055` have no `.set` file. They are
  skipped and listed at the start of each run.
- **Group labels are coded, not named.** `Preprocessing/PROMENAD_suivi_sujets.xlsx` lists 55 subjects with a
  `Group` column (30 `S`, 25 `T`; it matches the letter in the file name) but nothing says which letter is ADHD.
  `S` = *sujet* (patient) and `T` = *témoin* (control) is a guess from French, not documented. Of the 43
  recordings with a `.set` file, 17 are `S` and 22 `T`; four have no sheet row under that name.
- **No codebook.** The marker names mislead: the marker named "Answer" (`9`) is the
  onset of the choice display.
- **Undocumented marker.** `0` precedes every named marker by about 32 ms. The
  named markers are used.

## `campbell`

### Differences from the paper

The paper's method description is short, so the authors' MATLAB scripts (in
`code/` of the dataset) fill the gaps.

| Step | Paper | Authors' scripts | Here |
| --- | --- | --- | --- |
| Reference | average | CPz recovered, mastoids and eyes dropped, then average | as the scripts |
| Bad channels | visual inspection | FASTER and EEGLAB rejection, plus hand-picked channels | `pyprep` RANSAC, plus the hand-picked channels |
| Bad epochs | visual inspection, removed | FASTER, removed | automatic marking, kept and flagged |
| ICA | removes eye blinks | Infomax; blink component picked by VEOG correlation and by hand | extended Picard; ICLabel blink components with a VEOG correlation of at least 0.3 |
| Event | stimulus presentation | stimulus and feedback | stimulus and feedback; feedback is the model input |
| Baseline | not specified | -200 to 0 ms | -200 to 0 ms |

Hand-picked channels in `APPLE_GC_Bandit.m`, by original ID: `10615` (channel 16),
`10624` (O2), `10625` (O1, Pz), `10634` (O1), `10636` (Pz).

### Problems

- **Stimulus replacements are missing.** Every 5-9 trials one option is replaced by
  a new stimulus. `events.tsv` does not record this, and the authors' behaviour
  files are not part of the dataset. Without it, a model treats the new stimulus as
  the old one.
  - The reward estimates in `code/Model/<id>_aud_pomdp_itrl_values.txt` (columns
    5-8: chosen option, A, B, C; one row per response) line up with the events on
    all 304 responses of `sub-001`.
  - Counting wins and losses reproduces these estimates only for the early trials,
    so recovering the replacements from them is **not verified**. Asking the
    authors for the behaviour files is the safer route.
- **The data is not downloaded by cloning.** EEG, scripts and model files are
  git-annex pointers. The EEG is about 8.3 GB; the files are public at
  `https://s3.amazonaws.com/openneuro.org/ds004595/<path>`.
- **Garbled triggers** in `sub-026`, `sub-027` and `sub-028`: each code is split
  into an `S` and an `R` marker at the same time and is read as `16 * R + S`.
- **Blocks are not independent sessions.** The task pauses after trials 80, 160 and
  240 (`sub-003`, `-006`, `-015`, `-032` have no visible pause). `block` marks these
  parts for data splits; the bandit itself runs on, so a model should not reset its
  memory there. The leakage test's behaviour model does reset per block.
- **Binary payoffs.** A median split on the payoff can leave one side empty, so
  `qc.py` then counts trials at the median as high.
- **Short gaps around feedback.** In `sub-001`, the response comes 150-360 ms before
  feedback, so the baseline contains the button press. The next stimulus comes at
  least 1.7 s after feedback, so feedback epochs do not reach into the next trial.
- **Ground electrode is unclear.** The paper says FPz, the dataset's `eeg.json` says
  AFz, which is also listed as a recorded channel.

Group labels (27 AUD, 26 CTRL) are in `participants.tsv`.
