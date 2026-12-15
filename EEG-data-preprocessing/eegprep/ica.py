"""Fit ICA on a high-passed copy, label components with ICLabel, reconstruct the data."""

import warnings

import mne
import numpy as np
import pandas as pd
from mne_icalabel import label_components

from eegprep import marks
from eegprep.settings import Settings
from eegprep.study import Study

# Which ICLabel classes a variant keeps ("include") or removes ("exclude")
RECONSTRUCTIONS = {
    "brain": ("include", ("brain",)),
    "artifact": ("exclude", ("eye blink", "heart beat", "muscle artifact")),
    "blink": ("exclude", ("eye blink",)),
    # the authors' bemobil setting (iclabel_classes [1, 7]): Brain and Other are kept
    "brain_other": ("include", ("brain", "other")),
}


def amplitude_annotations(raw: mne.io.BaseRaw, reject_uv: float) -> mne.Annotations:
    """One-second windows with extreme amplitudes, left out of the ICA fit only."""
    data = raw.get_data(picks="eeg") * 1e6
    size = int(raw.info["sfreq"])
    starts = np.arange(0, data.shape[1] - size + 1, size)
    onsets = [s / raw.info["sfreq"] for s in starts
              if np.ptp(data[:, s:s + size], axis=1).max() > reject_uv]
    return mne.Annotations(onsets, [1.0] * len(onsets), ["BAD_amplitude"] * len(onsets))


def excluded_percentage(raw: mne.io.BaseRaw) -> float:
    """Share of task samples (breaks not counted) that the ICA fit does not see."""
    task = ~marks.mask(raw, "BAD_break")
    return float(100 * marks.mask(raw)[task].mean())


def fit_ica(raw_copy: mne.io.BaseRaw, rank: int, settings: Settings) -> mne.preprocessing.ICA:
    ica = mne.preprocessing.ICA(n_components=rank, method="picard",
                                fit_params=dict(extended=True, ortho=False),
                                max_iter=settings.ica_max_iter, random_state=settings.seed)
    ica.fit(raw_copy, picks="eeg", reject_by_annotation=True)
    return ica


def eog_correlations(ica: mne.preprocessing.ICA, raw: mne.io.BaseRaw) -> np.ndarray:
    """Absolute correlation of each component with the EOG, outside BAD annotations."""
    good = ~marks.mask(raw)
    sources = ica.get_sources(raw).get_data()[:, good]
    eog = raw.get_data(picks="eog")[0, good]
    return np.abs([np.corrcoef(source, eog)[0, 1] for source in sources])


def components(labels: list[str], classes: tuple[str, ...]) -> list[int]:
    return [i for i, label in enumerate(labels) if label in classes]


def run(study: Study, subject: str) -> None:
    settings = study.settings
    folder = settings.subject_dir(subject)
    raw = mne.io.read_raw_fif(folder / "clean_raw.fif", preload=True)
    n_interpolated = settings.read_log(subject, "clean")["n_interpolated"]
    rank = len(mne.pick_types(raw.info, eeg=True)) - n_interpolated - 1  # -1: average reference

    copy = raw.copy().filter(*settings.ica_band, picks=["eeg", "eog"])
    marks.add(copy, amplitude_annotations(copy, settings.ica_reject_uv))

    ica = fit_ica(copy, rank, settings)
    labelling = raw.copy().filter(settings.label_highpass, settings.ica_band[1], picks=["eeg", "eog"])
    with warnings.catch_warnings():
        # ICLabel expects 1-100 Hz; the authors label unfiltered data, see Settings.label_highpass
        warnings.filterwarnings("ignore", message=".*not filtered between 1 and 100 Hz.*")
        result = label_components(labelling, ica, method="iclabel")
    labels = list(result["labels"])
    correlation = eog_correlations(ica, copy)
    labelled = components(labels, RECONSTRUCTIONS["blink"][1])
    blinks = [i for i in labelled if correlation[i] >= settings.blink_min_eog_correlation]
    if "blink" in settings.variants and not blinks:
        print(f"WARNING {subject}: no eye blink component follows the EOG, blinks remain", flush=True)

    for variant in settings.variants:
        mode, classes = RECONSTRUCTIONS[variant]
        picked = blinks if variant == "blink" else components(labels, classes)
        if mode == "include" and not picked:
            raise RuntimeError(f"{subject}: ICLabel found no {variant} component")
        # n_pca_components=rank: otherwise MNE adds the leftover PCA dimensions back
        cleaned = ica.apply(raw.copy(), n_pca_components=rank, **{mode: picked})
        cleaned.save(folder / f"{variant}_raw.fif", overwrite=True)

    ica.save(folder / "solution-ica.fif", overwrite=True)
    pd.DataFrame({"component": range(len(labels)), "label": labels,
                  "probability": result["y_pred_proba"],
                  "eog_correlation": correlation}).to_csv(folder / "ica_labels.csv", index=False)
    settings.write_log(subject, "ica", {
        "rank": rank,
        "n_iterations": int(ica.n_iter_),
        "percent_excluded_from_fit": excluded_percentage(copy),
        "n_brain": len(components(labels, RECONSTRUCTIONS["brain"][1])),
        "n_eye_heart_muscle": len(components(labels, RECONSTRUCTIONS["artifact"][1])),
        "n_blink": len(blinks),
        "n_blink_iclabel": len(labelled),
        "blink_eog_correlation": float(correlation[blinks].max()) if blinks else None,
        "max_eog_correlation": float(correlation.max()),
        "label_counts": pd.Series(labels).value_counts().to_dict(),
    })
