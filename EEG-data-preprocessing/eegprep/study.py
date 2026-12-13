"""What a dataset provides to the shared stages, and how it is looked up."""

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module

import mne
import pandas as pd

from eegprep.settings import ROOT, Settings


@dataclass(frozen=True)
class Study:
    settings: Settings

    # () -> (complete subjects, {incomplete subject: reason})
    find_subjects: Callable[[], tuple[list[str], dict[str, str]]]

    # subject -> (raw, offset). The raw recording is cropped to the task, has its
    # channels typed "eeg" or "eog", a montage, and breaks annotated as "BAD_break".
    # offset is the time in s removed from the start.
    # Channels listed in raw.info["bads"] are interpolated besides the detected ones.
    load_raw: Callable[[str], tuple[mne.io.BaseRaw, float]]

    # subject -> one row per trial in presentation order, with the columns
    # participant, block, trial, choice (0-based, NA if missed), reward, rt_ms,
    # missed, choice_onset, response_onset, feedback_onset (s, uncropped recording).
    # Further columns are kept as they are.
    read_trials: Callable[[str], pd.DataFrame]


def available() -> list[str]:
    return sorted(path.parent.name for path in (ROOT / "eegdatasets").glob("*/config.py"))


def load(name: str) -> Study:
    """Import eegdatasets/<name>: config.SETTINGS, recording.py and events.py."""
    config, recording, events = (import_module(f"eegdatasets.{name}.{module}")
                                 for module in ("config", "recording", "events"))
    return Study(config.SETTINGS, recording.find_subjects, recording.load_raw, events.read_trials)
