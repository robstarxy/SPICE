"""Annotation times relative to the start of the data.

On a cropped recording MNE stores onsets including `raw.first_time`, but expects
onsets without it when they are set. All conversions happen here.
"""

import mne
import numpy as np


def relative(raw: mne.io.BaseRaw) -> mne.Annotations:
    """The recording's annotations with onsets counted from the data start."""
    stored = raw.annotations
    return mne.Annotations(stored.onset - raw.first_time, stored.duration, stored.description)


def add(raw: mne.io.BaseRaw, new: mne.Annotations) -> None:
    """Add annotations whose onsets are counted from the data start."""
    raw.set_annotations(relative(raw) + new)


def mask(raw: mne.io.BaseRaw, prefix: str = "BAD") -> np.ndarray:
    """True for every sample inside an annotation whose description starts with `prefix`."""
    sfreq = raw.info["sfreq"]
    marked = np.zeros(raw.n_times, dtype=bool)
    for annotation in relative(raw):
        if annotation["description"].startswith(prefix):
            first = int(round(annotation["onset"] * sfreq))
            last = int(round((annotation["onset"] + annotation["duration"]) * sfreq))
            marked[max(first, 0):max(last, 0)] = True
    return marked
