"""Mark artifacts, remove line noise, interpolate bad channels, average reference."""

import mne
import numpy as np
from meegkit.dss import dss_line
from pyprep import NoisyChannels
from scipy.signal import welch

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


def line_peak(data: np.ndarray, sfreq: float, line_freq: float, search: float) -> tuple[float, float]:
    """(frequency, power relative to its flanks) of the strongest peak near the line frequency.

    `data` has shape (n_times, n_channels). The flanks are 4 Hz wide, 4 Hz away on each side.
    """
    freqs, power = welch(data, fs=sfreq, nperseg=int(8 * sfreq), axis=0)
    power = power.mean(axis=1)
    flanks = ((freqs >= line_freq - 6) & (freqs <= line_freq - 2)) | ((freqs >= line_freq + 2) & (freqs <= line_freq + 6))
    near = (freqs >= line_freq - search) & (freqs <= line_freq + search)
    peak = np.argmax(power[near])
    return float(freqs[near][peak]), float(power[near][peak] / np.median(power[flanks]))


def remove_line_noise(raw: mne.io.BaseRaw, settings: Settings) -> dict:
    """Zapline-Plus style: find the line frequency, remove DSS components until the peak is gone.

    meegkit's `dss_line_iter` is not used: it hands back the unchanged data when its first pass
    over-corrects, which left a visible 50 Hz peak in the recordings.
    """
    picks = mne.pick_types(raw.info, eeg=True)
    sfreq = raw.info["sfreq"]
    data = raw.get_data(picks=picks).T * 1e6
    frequency, before = line_peak(data, sfreq, settings.line_freq, settings.line_search)
    after, n_components = before, 0
    while after > settings.line_noise_target and n_components < settings.line_noise_max_components:
        n_components += 1
        cleaned, _ = dss_line(data, frequency, sfreq, nremove=n_components, nfft=1024)
        after = line_peak(cleaned, sfreq, settings.line_freq, settings.line_search)[1]
    if n_components:
        raw._data[picks] = cleaned.T * 1e-6
    return {"line_noise_frequency": frequency, "line_noise_components": n_components,
            "line_peak_before": before, "line_peak_after": after}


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
    line_noise = remove_line_noise(raw, settings)
    detected, flags = find_bad_channels(raw, settings)
    bads = sorted(set(detected) | set(known))
    raw.info["bads"] = bads
    raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average", projection=False)  # EEG channels only, not the EOG

    raw.save(settings.subject_dir(subject) / "clean_raw.fif", overwrite=True)
    settings.write_log(subject, "clean", {
        "crop_offset_s": offset,
        "duration_min": float(raw.times[-1] / 60),
        **line_noise,
        "bad_channels": bads,
        "n_interpolated": len(bads),
        "bad_channel_flags": flags,
        "percent_marked_auto": float(100 * marks.mask(raw, "BAD_auto").mean()),
        "percent_marked_manual": float(100 * marks.mask(raw, "BAD_manual").mean()),
    })
