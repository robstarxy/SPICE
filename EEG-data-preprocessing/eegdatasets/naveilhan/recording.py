"""Find complete recordings, load them and cut them to the task."""

import mne

from eegdatasets.naveilhan import config
from eegdatasets.naveilhan.events import SUFFIX, read_events, set_path


def find_subjects() -> tuple[list[str], dict[str, str]]:
    """Return (complete subjects, {incomplete subject: reason})."""
    stems = sorted({p.stem.removesuffix(SUFFIX) for p in config.RAW_DIR.glob(f"*{SUFFIX}.*")})
    complete, incomplete = [], {}
    for subject in stems:
        header, data = set_path(subject), set_path(subject).with_suffix(".fdt")
        if not header.exists():
            incomplete[subject] = "no .set file"
        elif not data.exists():
            incomplete[subject] = "no .fdt file"
        else:
            complete.append(subject)
    return complete, incomplete


def read_recording(subject: str) -> mne.io.BaseRaw:
    raw = mne.io.read_raw_eeglab(set_path(subject), preload=True)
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


def load_raw(subject: str) -> tuple[mne.io.BaseRaw, float]:
    recorded = read_events(subject)
    raw = read_recording(subject)
    offset = crop_to_task(raw, recorded)
    raw.set_annotations(break_annotations(recorded, offset, raw.times[-1]))
    return raw, offset
