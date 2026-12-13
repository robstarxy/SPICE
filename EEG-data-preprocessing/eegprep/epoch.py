"""Band-pass, resample and epoch; keeps one epoch per trial, flagged instead of dropped."""

import mne
import numpy as np
import pandas as pd

from eegprep import marks
from eegprep.settings import Settings
from eegprep.study import Study


def filter_and_resample(path, settings: Settings) -> mne.io.BaseRaw:
    raw = mne.io.read_raw_fif(path, preload=True)
    raw.filter(*settings.final_band, picks=["eeg", "eog"])
    return raw.resample(settings.final_sfreq)


def epoch_trials(raw: mne.io.BaseRaw, onsets: np.ndarray,
                 settings: Settings) -> tuple[np.ndarray, np.ndarray]:
    """Epoch around `onsets` (s from the data start; NaN = no event).

    Returns (data in uV of shape (n_trials, n_channels, n_times), times). Trials
    without an epoch stay zero and are NaN-onset trials or lie outside the data.
    """
    valid = np.flatnonzero(np.isfinite(onsets))
    samples = np.round(onsets[valid] * raw.info["sfreq"]).astype(int) + raw.first_samp
    event_array = np.column_stack([samples, np.zeros_like(samples), np.ones_like(samples)])
    epochs = mne.Epochs(raw, event_array, tmin=settings.epoch_window[0], tmax=settings.epoch_window[1],
                        baseline=settings.baseline, picks=["eeg", "eog"], preload=True,
                        reject_by_annotation=False, proj=False)
    values = epochs.get_data(copy=True) * 1e6
    data = np.zeros((len(onsets), *values.shape[1:]), dtype=np.float32)
    data[valid[epochs.selection]] = values
    return data, epochs.times


def overlaps_bad(raw: mne.io.BaseRaw, onsets: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """True where the model window of a trial overlaps a BAD annotation (or has no event)."""
    marked = marks.mask(raw)
    bad = ~np.isfinite(onsets)
    for trial in np.flatnonzero(~bad):
        first, last = (int(round((onsets[trial] + edge) * raw.info["sfreq"])) for edge in window)
        bad[trial] = first < 0 or last > raw.n_times or marked[first:last].any()
    return bad


def save_epochs(path, raw: mne.io.BaseRaw, onsets: np.ndarray, settings: Settings) -> np.ndarray:
    data, times = epoch_trials(raw, onsets, settings)
    missing = overlaps_bad(raw, onsets, settings.model_window)
    eeg = mne.pick_types(raw.info, eeg=True)
    eog = mne.pick_types(raw.info, eeg=False, eog=True)
    picks = mne.pick_types(raw.info, eeg=True, eog=True)
    np.savez_compressed(
        path,
        eeg=data[:, np.isin(picks, eeg)],
        eog=data[:, np.isin(picks, eog)],
        eeg_missing=missing,
        times=times,
        ch_names=np.array([raw.ch_names[i] for i in eeg]),
        sfreq=raw.info["sfreq"],
    )
    return missing


def run(study: Study, subject: str) -> None:
    settings = study.settings
    folder = settings.subject_dir(subject)
    trials = pd.read_csv(folder / "trials.csv")
    offset = settings.read_log(subject, "clean")["crop_offset_s"]
    feedback = trials["feedback_onset"].to_numpy() - offset
    choice = trials["choice_onset"].to_numpy() - offset

    main = settings.variants[0]
    for variant in settings.variants:
        raw = filter_and_resample(folder / f"{variant}_raw.fif", settings)
        missing = save_epochs(folder / f"epochs_feedback_{variant}.npz", raw, feedback, settings)
        if variant == main:
            missing_main = missing
            missing_choice = save_epochs(folder / f"epochs_choice_{variant}.npz", raw, choice, settings)

    trials["eeg_missing"] = missing_main
    trials["eeg_missing_choice"] = missing_choice
    trials.to_csv(folder / "trials.csv", index=False)
    settings.write_log(subject, "epoch", {
        "n_trials": len(trials),
        "n_flagged": int(missing_main.sum()),
        "n_flagged_choice": int(missing_choice.sum()),
    })
