"""Load one subject's epochs for EEGNet and the RNN (needs only numpy and pandas)."""

from importlib import import_module

import numpy as np
import pandas as pd


def load_subject(dataset: str, subject: str, train_blocks: list[int] | None = None,
                 variant: str | None = None):
    """Return (eeg, trials) of one subject.

    dataset: folder name in eegdatasets/, e.g. "naveilhan".

    eeg: float32 array (n_trials, n_channels, n_times), feedback-locked and z-scored
        per channel. Flagged trials (`trials["eeg_missing"]`) are zero, i.e. the
        channel mean. Trial t's EEG follows the choice and payoff of trial t, so it
        may be used to predict the choice of trial t+1, never that of trial t.
    trials: DataFrame aligned with eeg (participant, block, trial, choice, reward, ...).

    train_blocks: blocks used for the z-score statistics. None uses all of the
        subject's trials (subject-wise splits, where the subject is held out).
    variant: ICA reconstruction; None takes the dataset's main one.
    """
    settings = import_module(f"eegdatasets.{dataset}.config").SETTINGS
    folder = settings.output_dir / subject
    trials = pd.read_csv(folder / "trials.csv")
    with np.load(folder / f"epochs_feedback_{variant or settings.variants[0]}.npz") as file:
        times, eeg, missing = file["times"], file["eeg"], file["eeg_missing"]

    start, stop = settings.model_window
    first = int(np.argmin(np.abs(times - start)))
    n_times = int(round((stop - start) * settings.final_sfreq))
    eeg = eeg[:, :, first:first + n_times]

    train = ~missing
    if train_blocks is not None:
        train &= trials["block"].isin(train_blocks).to_numpy()
    mean = eeg[train].mean(axis=(0, 2), keepdims=True)
    std = eeg[train].std(axis=(0, 2), keepdims=True)
    eeg = (eeg - mean) / std
    eeg[missing] = 0.0
    return eeg.astype(np.float32), trials
