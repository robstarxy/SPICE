"""Fit ICA on a high-passed copy, label components with ICLabel, reconstruct the data."""

import warnings

import mne
import numpy as np
import pandas as pd
from mne_icalabel import label_components

import config
import marks


def amplitude_annotations(raw: mne.io.BaseRaw) -> mne.Annotations:
    """One-second windows with extreme amplitudes, left out of the ICA fit only."""
    data = raw.get_data(picks="eeg") * 1e6
    size = int(raw.info["sfreq"])
    starts = np.arange(0, data.shape[1] - size + 1, size)
    onsets = [s / raw.info["sfreq"] for s in starts
              if np.ptp(data[:, s:s + size], axis=1).max() > config.ICA_REJECT_UV]
    return mne.Annotations(onsets, [1.0] * len(onsets), ["BAD_amplitude"] * len(onsets))


def excluded_percentage(raw: mne.io.BaseRaw) -> float:
    """Share of task samples (breaks not counted) that the ICA fit does not see."""
    task = ~marks.mask(raw, "BAD_break")
    return float(100 * marks.mask(raw)[task].mean())


def fit_ica(raw_copy: mne.io.BaseRaw, rank: int) -> mne.preprocessing.ICA:
    ica = mne.preprocessing.ICA(n_components=rank, method="picard",
                                fit_params=dict(extended=True, ortho=False),
                                max_iter=config.ICA_MAX_ITER, random_state=config.SEED)
    ica.fit(raw_copy, picks="eeg", reject_by_annotation=True)
    return ica


def run(subject: str) -> None:
    folder = config.subject_dir(subject)
    raw = mne.io.read_raw_fif(folder / "clean_raw.fif", preload=True)
    n_interpolated = config.read_log(subject, "clean")["n_interpolated"]
    rank = config.N_EEG_CHANNELS - n_interpolated - 1  # -1: average reference

    copy = raw.copy().filter(*config.ICA_BAND, picks=["eeg", "eog"])
    marks.add(copy, amplitude_annotations(copy))

    ica = fit_ica(copy, rank)
    with warnings.catch_warnings():
        # ICLabel expects a 1-100 Hz band; the 1.5 Hz edge follows Naveilhan et al.
        warnings.filterwarnings("ignore", message=".*not filtered between 1 and 100 Hz.*")
        result = label_components(copy, ica, method="iclabel")
    labels = list(result["labels"])
    brain = [i for i, label in enumerate(labels) if label == "brain"]
    if not brain:
        raise RuntimeError(f"{subject}: ICLabel found no brain component")
    artifacts = [i for i, label in enumerate(labels) if label in config.ARTIFACT_LABELS]

    # n_pca_components=rank: otherwise MNE adds the leftover PCA dimensions back
    reconstructions = {
        "brain": dict(include=brain),
        "artifact": dict(exclude=artifacts),
    }
    for variant in config.VARIANTS:
        cleaned = ica.apply(raw.copy(), n_pca_components=rank, **reconstructions[variant])
        cleaned.save(folder / f"{variant}_raw.fif", overwrite=True)

    ica.save(folder / "solution-ica.fif", overwrite=True)
    pd.DataFrame({"component": range(len(labels)), "label": labels,
                  "probability": result["y_pred_proba"]}).to_csv(folder / "ica_labels.csv", index=False)
    config.write_log(subject, "ica", {
        "rank": rank,
        "n_iterations": int(ica.n_iter_),
        "percent_excluded_from_fit": excluded_percentage(copy),
        "n_brain": len(brain),
        "n_eye_heart_muscle": len(artifacts),
        "label_counts": pd.Series(labels).value_counts().to_dict(),
    })
