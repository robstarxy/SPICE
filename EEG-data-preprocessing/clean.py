"""Crop, mark artifacts, remove line noise, interpolate bad channels, average reference."""

import mne
import numpy as np
from meegkit import dss
from pyprep import NoisyChannels

import config
import events
import marks


def load_raw(subject: str) -> mne.io.BaseRaw:
    raw = mne.io.read_raw_eeglab(events.set_path(subject), preload=True)
    if raw.info["sfreq"] != config.RAW_SFREQ:
        raise ValueError(f"{subject}: expected {config.RAW_SFREQ} Hz, got {raw.info['sfreq']}")
    raw.set_channel_types({config.EOG_CHANNEL: "eog"})
    n_eeg = len(mne.pick_types(raw.info, eeg=True))
    if n_eeg != config.N_EEG_CHANNELS:
        raise ValueError(f"{subject}: expected {config.N_EEG_CHANNELS} EEG channels, got {n_eeg}")
    raw.set_montage("colin27_1005", match_case=False)
    return raw


def crop_to_task(raw: mne.io.BaseRaw, recorded: list[dict]) -> float:
    """Cut setup and practice periods. Returns the removed time at the start (s)."""
    game_onsets = [m["onset"] for m in recorded
                   if m["type"] == config.CHOICE_ONSET and str(m["blockCode"]) == config.GAME_BLOCK]
    trial_marks = [m["onset"] for m in recorded
                   if m["type"] in config.FEEDBACK_SLOT or m["type"] == config.CHOICE_ONSET]
    start = max(game_onsets[0] - config.CROP_MARGIN, 0.0)
    stop = min(trial_marks[-1] + config.CROP_MARGIN, raw.times[-1])
    raw.set_annotations(None)
    raw.crop(start, stop)
    # crop() snaps to a sample; return the exact offset
    return float(raw.first_samp / raw.info["sfreq"])


def break_annotations(recorded: list[dict], offset: float, duration: float) -> mne.Annotations:
    onsets, lengths = [], []
    for i, mark in enumerate(recorded):
        if mark["type"] != config.BREAK_START:
            continue
        end = next((m["onset"] for m in recorded[i + 1:] if m["type"] == config.BLOCK_START), mark["onset"])
        start = mark["onset"] - offset
        if 0 <= start < duration:
            onsets.append(start)
            lengths.append(end - mark["onset"])
    return mne.Annotations(onsets, lengths, ["BAD_break"] * len(onsets))


def artifact_annotations(raw: mne.io.BaseRaw) -> mne.Annotations:
    """Mark windows in which most channels have unusually large amplitudes.

    Using the median across channels keeps blinks (frontal channels only) unmarked,
    so ICA still gets to model them.
    """
    data = raw.copy().pick("eeg").filter(*config.ARTIFACT_BAND).get_data()
    sfreq = raw.info["sfreq"]
    size, step = int(config.ARTIFACT_WINDOW * sfreq), int(config.ARTIFACT_STEP * sfreq)
    starts = np.arange(0, data.shape[1] - size + 1, step)
    amplitude = np.array([np.median(np.ptp(data[:, s:s + size], axis=1)) for s in starts])

    in_break = marks.mask(raw, "BAD_break")
    task = np.array([not in_break[s:s + size].any() for s in starts])

    median = np.median(amplitude[task])
    spread = 1.4826 * np.median(np.abs(amplitude[task] - median))
    bad = task & ((amplitude - median) / spread > config.ARTIFACT_Z)
    onsets = starts[bad] / sfreq
    return mne.Annotations(onsets, [config.ARTIFACT_WINDOW] * len(onsets), ["BAD_auto"] * len(onsets))


def manual_annotations(subject: str) -> mne.Annotations | None:
    """Optional hand-made marks, in seconds from the start of clean_raw.fif."""
    path = config.ANNOTATION_DIR / f"{subject}.txt"
    return mne.read_annotations(path) if path.exists() else None


def remove_line_noise(raw: mne.io.BaseRaw) -> int:
    picks = mne.pick_types(raw.info, eeg=True)
    data = raw.get_data(picks=picks).T * 1e6
    cleaned, n_iterations = dss.dss_line_iter(data, config.LINE_FREQ, raw.info["sfreq"])
    raw._data[picks] = cleaned.T * 1e-6
    return int(n_iterations)


def find_bad_channels(raw: mne.io.BaseRaw) -> tuple[list[str], dict[str, int]]:
    """Return (bad channels, {channel: number of runs that flagged it})."""
    flags: dict[str, int] = {}
    flat: list[str] = []
    for run_index in range(config.BAD_CHANNEL_RUNS):
        detector = NoisyChannels(raw, random_state=config.SEED + run_index,
                                 reject_by_annotation="omit")
        if run_index == 0:
            detector.find_bad_by_nan_flat()
            flat = list(detector.bad_by_flat) + list(detector.bad_by_nan)
        detector.find_bad_by_ransac(corr_thresh=config.BAD_CHANNEL_CORRELATION,
                                    frac_bad=config.BAD_CHANNEL_FRACTION)
        for name in detector.bad_by_ransac:
            flags[str(name)] = flags.get(str(name), 0) + 1
    bads = {name for name, n in flags.items() if n >= config.BAD_CHANNEL_MIN_FLAGS}
    return sorted(bads | {str(name) for name in flat}), flags


def run(subject: str) -> None:
    recorded = events.read_events(subject)
    raw = load_raw(subject)
    offset = crop_to_task(raw, recorded)

    raw.set_annotations(break_annotations(recorded, offset, raw.times[-1]))
    marks.add(raw, artifact_annotations(raw))
    manual = manual_annotations(subject)
    if manual is not None:
        marks.add(raw, mne.Annotations(manual.onset, manual.duration, manual.description))

    n_line_iterations = remove_line_noise(raw)
    bads, flags = find_bad_channels(raw)
    raw.info["bads"] = bads
    raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference("average", projection=False)  # EEG channels only, not the EOG

    raw.save(config.subject_dir(subject) / "clean_raw.fif", overwrite=True)
    config.write_log(subject, "clean", {
        "crop_offset_s": offset,
        "duration_min": float(raw.times[-1] / 60),
        "line_noise_iterations": n_line_iterations,
        "bad_channels": bads,
        "n_interpolated": len(bads),
        "bad_channel_flags": flags,
        "percent_marked_auto": float(100 * marks.mask(raw, "BAD_auto").mean()),
        "percent_marked_manual": float(100 * marks.mask(raw, "BAD_manual").mean()),
    })
