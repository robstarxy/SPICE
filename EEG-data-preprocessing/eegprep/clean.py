"""Mark artifacts, remove line noise, interpolate bad channels, average reference."""

import mne
import numpy as np
from meegkit import dss
from pyprep import NoisyChannels

from eegprep import marks
from eegprep.settings import Settings
from eegprep.study import Study


def artifact_annotations(raw: mne.io.BaseRaw, settings: Settings) -> mne.Annotations:
    """Mark windows in which most channels have unusually large amplitudes.

    Using the median across channels keeps blinks (frontal channels only) unmarked,
    so ICA still gets to model them.
    """
    data = raw.copy().pick("eeg").filter(*settings.artifact_band).get_data()
    sfreq = raw.info["sfreq"]
    size, step = int(settings.artifact_window * sfreq), int(settings.artifact_step * sfreq)
    starts = np.arange(0, data.shape[1] - size + 1, step)
    amplitude = np.array([np.median(np.ptp(data[:, s:s + size], axis=1)) for s in starts])

    in_break = marks.mask(raw, "BAD_break")
    task = np.array([not in_break[s:s + size].any() for s in starts])

    median = np.median(amplitude[task])
    spread = 1.4826 * np.median(np.abs(amplitude[task] - median))
    bad = task & ((amplitude - median) / spread > settings.artifact_z)
    onsets = starts[bad] / sfreq
    return mne.Annotations(onsets, [settings.artifact_window] * len(onsets), ["BAD_auto"] * len(onsets))


def manual_annotations(subject: str, settings: Settings) -> mne.Annotations | None:
    """Optional hand-made marks, in seconds from the start of clean_raw.fif."""
    path = settings.annotation_dir / f"{subject}.txt"
    return mne.read_annotations(path) if path.exists() else None


def remove_line_noise(raw: mne.io.BaseRaw, line_freq: float) -> int:
    picks = mne.pick_types(raw.info, eeg=True)
    data = raw.get_data(picks=picks).T * 1e6
    cleaned, n_iterations = dss.dss_line_iter(data, line_freq, raw.info["sfreq"])
    raw._data[picks] = cleaned.T * 1e-6
    return int(n_iterations)


def find_bad_channels(raw: mne.io.BaseRaw, settings: Settings) -> tuple[list[str], dict[str, int]]:
    """Return (bad channels, {channel: number of runs that flagged it})."""
    flags: dict[str, int] = {}
    flat: list[str] = []
    for run_index in range(settings.bad_channel_runs):
        detector = NoisyChannels(raw, random_state=settings.seed + run_index,
                                 reject_by_annotation="omit")
        if run_index == 0:
            detector.find_bad_by_nan_flat()
            flat = list(detector.bad_by_flat) + list(detector.bad_by_nan)
        detector.find_bad_by_ransac(corr_thresh=settings.bad_channel_correlation,
                                    frac_bad=settings.bad_channel_fraction)
        for name in detector.bad_by_ransac:
            flags[str(name)] = flags.get(str(name), 0) + 1
    threshold = settings.bad_channel_min_flags
    ranked = sorted(flags.values(), reverse=True)
    if len(ranked) >= settings.bad_channel_max:
        # bemobil: raise the threshold to the flag count of the cap-th channel (ties may exceed the cap)
        threshold = max(threshold, ranked[settings.bad_channel_max - 1])
    bads = {name for name, n in flags.items() if n >= threshold}
    return sorted(bads | {str(name) for name in flat}), flags


def run(study: Study, subject: str) -> None:
    settings = study.settings
    raw, offset = study.load_raw(subject)

    marks.add(raw, artifact_annotations(raw, settings))
    manual = manual_annotations(subject, settings)
    if manual is not None:
        marks.add(raw, mne.Annotations(manual.onset, manual.duration, manual.description))

    known = list(raw.info["bads"])  # named by the dataset, interpolated in any case
    n_line_iterations = remove_line_noise(raw, settings.line_freq)
    detected, flags = find_bad_channels(raw, settings)
    bads = sorted(set(detected) | set(known))
    raw.info["bads"] = bads
    raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average", projection=False)  # EEG channels only, not the EOG

    raw.save(settings.subject_dir(subject) / "clean_raw.fif", overwrite=True)
    settings.write_log(subject, "clean", {
        "crop_offset_s": offset,
        "duration_min": float(raw.times[-1] / 60),
        "line_noise_iterations": n_line_iterations,
        "bad_channels": bads,
        "n_interpolated": len(bads),
        "bad_channel_flags": flags,
        "percent_marked_auto": float(100 * marks.mask(raw, "BAD_auto").mean()),
        "percent_marked_manual": float(100 * marks.mask(raw, "BAD_manual").mean()),
    })
