"""Load one subject's epochs for EEGNet and the RNN (needs only numpy and pandas)."""

from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
MODEL_WINDOW = (-0.2, 0.8)  # s, end exclusive: 128 samples at 128 Hz


def load_subject(subject: str, train_blocks: list[int] | None = None,
                 variant: str = "brain", output_dir: Path = OUTPUT_DIR):
    """Return (eeg, trials) of one subject.

    eeg: float32 array (n_trials, 63, 128), feedback-locked and z-scored per channel.
        Flagged trials (`trials["eeg_missing"]`) are zero, i.e. the channel mean.
        Trial t's EEG follows the choice and payoff of trial t, so it may be used
        to predict the choice of trial t+1, never that of trial t.
    trials: DataFrame aligned with eeg (participant, block, trial, choice, reward, ...).

    train_blocks: blocks used for the z-score statistics. None uses all of the
        subject's trials (subject-wise splits, where the subject is held out).
    """
    folder = Path(output_dir) / subject
    trials = pd.read_csv(folder / "trials.csv")
    with np.load(folder / f"epochs_feedback_{variant}.npz") as file:
        times, eeg, missing = file["times"], file["eeg"], file["eeg_missing"]

    first = int(np.argmin(np.abs(times - MODEL_WINDOW[0])))
    n_times = int(round((MODEL_WINDOW[1] - MODEL_WINDOW[0]) * 128))
    eeg = eeg[:, :, first:first + n_times]

    train = ~missing
    if train_blocks is not None:
        train &= trials["block"].isin(train_blocks).to_numpy()
    mean = eeg[train].mean(axis=(0, 2), keepdims=True)
    std = eeg[train].std(axis=(0, 2), keepdims=True)
    eeg = (eeg - mean) / std
    eeg[missing] = 0.0
    return eeg.astype(np.float32), trials
