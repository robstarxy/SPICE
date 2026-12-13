"""Find downloaded recordings, load them and prepare their channels."""

import warnings

import mne

from eegdatasets.campbell import config
from eegdatasets.campbell.download import expected_size, recording_files
from eegdatasets.campbell.events import participants, read_trials


def find_subjects() -> tuple[list[str], dict[str, str]]:
    """Return (downloaded subjects, {other subject: reason})."""
    complete, incomplete = [], {}
    for subject in participants().index:
        files = recording_files(subject)
        if all((config.RAW_DIR / f).exists() and (config.RAW_DIR / f).stat().st_size == expected_size(f)
               for f in files):
            complete.append(subject)
        else:
            incomplete[subject] = "not downloaded"
    return complete, incomplete


def read_recording(subject: str) -> mne.io.BaseRaw:
    path = next(config.RAW_DIR / f for f in recording_files(subject) if f.endswith(".set"))
    with warnings.catch_warnings():
        # The only "boundary" event marks the start of the recording
        warnings.filterwarnings("ignore", message=".*boundary.*")
        raw = mne.io.read_raw_eeglab(path, preload=True)
    if raw.info["sfreq"] != config.RAW_SFREQ:
        raise ValueError(f"{subject}: expected {config.RAW_SFREQ} Hz, got {raw.info['sfreq']}")
    return raw.set_annotations(None)


def crop_to_task(raw: mne.io.BaseRaw, trials) -> float:
    """Cut setup and after-task periods. Returns the removed time at the start (s)."""
    start = max(trials["choice_onset"].iloc[0] - config.CROP_MARGIN, 0.0)
    stop = min(trials[["choice_onset", "feedback_onset"]].max().max() + config.CROP_MARGIN, raw.times[-1])
    raw.crop(start, stop)
    # crop() snaps to a sample; return the exact offset
    return float(raw.first_samp / raw.info["sfreq"])


def prepare_channels(raw: mne.io.BaseRaw) -> None:
    """VEOG from the two eye electrodes, peripherals dropped, CPz recovered, montage set."""
    above, below = (raw.ch_names.index(name) for name in config.EYE_CHANNELS)
    raw._data[above] -= raw._data[below]
    raw.set_channel_types({config.EYE_CHANNELS[0]: "eog"})
    raw.drop_channels([config.EYE_CHANNELS[1], *config.DROPPED_CHANNELS])
    raw.rename_channels({config.EYE_CHANNELS[0]: "VEOG"})
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Location for this channel.*")  # montage set below
        mne.add_reference_channels(raw, config.REFERENCE_CHANNEL, copy=False)
    n_eeg = len(mne.pick_types(raw.info, eeg=True))
    if n_eeg != config.N_EEG_CHANNELS:
        raise ValueError(f"expected {config.N_EEG_CHANNELS} EEG channels, got {n_eeg}")
    raw.set_montage("colin27_1005", match_case=False)
    # Without this, CPz stays flat and would be rejected as a bad channel
    raw.set_eeg_reference("average", projection=False)


def break_annotations(trials, offset: float) -> mne.Annotations:
    """Mark the pauses between trials, leaving the epochs on both sides unmarked."""
    cues = trials["choice_onset"].to_numpy()
    pauses = [(before, after) for before, after in zip(cues[:-1], cues[1:]) if after - before > config.PAUSE_GAP]
    onsets = [before + 3.5 - offset for before, _ in pauses]
    lengths = [after - before - 4.5 for before, after in pauses]
    return mne.Annotations(onsets, lengths, ["BAD_break"] * len(pauses))


def load_raw(subject: str) -> tuple[mne.io.BaseRaw, float]:
    trials = read_trials(subject)
    raw = read_recording(subject)
    offset = crop_to_task(raw, trials)
    raw.resample(config.CLEAN_SFREQ)
    prepare_channels(raw)
    raw.set_annotations(break_annotations(trials, offset))
    raw.info["bads"] = list(config.KNOWN_BAD_CHANNELS.get(trials["original_id"].iloc[0], ()))
    return raw, offset
