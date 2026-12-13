"""Turn the BIDS event table of a recording into one trial table."""

import re

import numpy as np
import pandas as pd

from eegdatasets.campbell import config


def participants() -> pd.DataFrame:
    """participants.tsv indexed by participant ID, with the original ID as a string."""
    table = pd.read_csv(config.BIDS_DIR / "participants.tsv", sep="\t", dtype={"Original_ID": str})
    return table.set_index("participant_id")


def read_events(subject: str) -> pd.DataFrame:
    """All triggers of a recording as (onset in s, code).

    Three recordings split each trigger above 15 into an "S" and an "R" marker at
    the same time; the code is then 16 * R + S.
    """
    path = config.BIDS_DIR / subject / "eeg" / f"{subject}_task-{config.TASK}_events.tsv"
    table = pd.read_csv(path, sep="\t")
    events = []
    for onset, rows in table.groupby("onset", sort=True):
        parts = {}
        for value in rows["value"].astype(str):
            match = re.fullmatch(r"([SR])\s*(\d+)", value.strip())
            if match:
                parts[match[1]] = int(match[2])
        if parts:
            events.append((float(onset), 16 * parts.get("R", 0) + parts.get("S", 0)))
    return pd.DataFrame(events, columns=["onset", "code"])


def build_trial_table(subject: str, events: pd.DataFrame) -> pd.DataFrame:
    """One row per trial in presentation order; "choice_onset" is the stimulus onset.

    `choice` is the chosen option (0 = A, 1 = B, 2 = C), `position` where it stood
    on screen. Options are replaced by new stimuli every few trials, which the
    recordings do not mark.
    """
    trials, current = [], None
    for onset, code in events.itertuples(index=False):
        if code in config.CUE_POSITIONS:
            current = {"participant": subject, "choice": np.nan, "reward": np.nan, "rt_ms": np.nan,
                       "missed": False, "choice_onset": onset, "response_onset": np.nan,
                       "feedback_onset": np.nan, "position": np.nan, "cue_code": code}
            trials.append(current)
        elif current is None:
            continue
        elif code in config.BUTTON_POSITION:
            position = config.BUTTON_POSITION[code]
            current["position"] = position
            current["choice"] = config.CUE_POSITIONS[current["cue_code"]].index(position)
            current["response_onset"] = onset
            current["rt_ms"] = 1000 * (onset - current["choice_onset"])
        elif code == config.NO_RESPONSE:
            current["missed"] = True
        elif code in config.FEEDBACK_REWARD:
            current["reward"] = config.FEEDBACK_REWARD[code]
            current["feedback_onset"] = onset

    table = pd.DataFrame(trials)
    if len(table) != config.N_TRIALS:
        raise ValueError(f"{subject}: expected {config.N_TRIALS} trials, got {len(table)}")
    inconsistent = table["missed"] != (table["choice"].isna() & table["feedback_onset"].isna())
    inconsistent |= table["choice"].isna() != table["reward"].isna()
    if inconsistent.any():
        raise ValueError(f"{subject}: incomplete triggers on trials {list(table.index[inconsistent])}")

    block = np.searchsorted(config.BLOCK_STARTS, table.index, side="right") - 1
    table.insert(1, "block", block)
    table.insert(2, "trial", table.groupby("block").cumcount())
    table["choice"] = table["choice"].astype("Int64")
    table["position"] = table["position"].astype("Int64")
    return table


def read_trials(subject: str) -> pd.DataFrame:
    table = build_trial_table(subject, read_events(subject))
    info = participants().loc[subject]
    table["original_id"] = info["Original_ID"]
    table["group"] = info["GROUP"]
    return table
