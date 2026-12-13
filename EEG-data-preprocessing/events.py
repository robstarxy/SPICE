"""Find complete recordings and turn their event markers into one trial table per subject."""

import numpy as np
import pandas as pd
from pymatreader import read_mat

import config

SUFFIX = "_merged_EEG"


def set_path(subject: str):
    return config.RAW_DIR / f"{subject}{SUFFIX}.set"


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


def _as_list(value) -> list:
    return list(value) if isinstance(value, (list, np.ndarray)) else [value]


def _number(value) -> float:
    """Event fields may be NaN, empty, or strings with a decimal comma."""
    if isinstance(value, str):
        value = value.replace(",", ".") or "nan"
    array = np.asarray(value, dtype=float)
    return float(array.ravel()[0]) if array.size else float("nan")


def read_events(subject: str) -> list[dict]:
    """All markers of a recording, with their onset in seconds."""
    content = read_mat(str(set_path(subject)))
    eeg = content.get("EEG", content)
    fields = {key: _as_list(value) for key, value in eeg["event"].items()}
    sfreq = float(eeg["srate"])
    events = [dict(zip(fields, values)) for values in zip(*fields.values())]
    for event in events:
        event["type"] = str(event["type"])
        event["onset"] = (float(event["latency"]) - 1) / sfreq  # EEGLAB latencies are 1-based
    return events


def build_trial_table(subject: str, events: list[dict]) -> pd.DataFrame:
    """One row per game trial (practice trials are dropped), in presentation order."""
    trials, current = [], None
    for event in events:
        code = event["type"]
        if code == config.CHOICE_ONSET:
            current = None
            if str(event["blockCode"]) != config.GAME_BLOCK:
                continue
            current = {
                "participant": subject,
                "block_code_number": int(_number(event["blockNum"])),
                "slot": _number(event["selectedSlot"]),
                "reward": _number(event["currentPayoff"]),
                "rt_ms": _number(event["selectionRT"]),
                "missed": False,
                "choice_onset": event["onset"],
                "response_onset": np.nan,
                "feedback_onset": np.nan,
                **{f"payoff_{i}": _number(event[f"payOff{i}"]) for i in range(1, 5)},
                **{f"mean_{i}": _number(event[f"mean{i}"]) for i in range(1, 5)},
            }
            trials.append(current)
        elif current is None:
            continue
        elif code in config.RESPONSE_SLOT:
            current["response_onset"] = event["onset"]
            current["marker_slot"] = config.RESPONSE_SLOT[code]
        elif code in config.FEEDBACK_SLOT:
            current["feedback_onset"] = event["onset"]
        elif code == config.NO_RESPONSE:
            current["missed"] = True

    table = pd.DataFrame(trials)
    mismatch = ~table["missed"] & (table["slot"] != table["marker_slot"])
    if mismatch.any():
        raise ValueError(f"{subject}: response marker and selectedSlot disagree on {mismatch.sum()} trials")
    table.loc[table["missed"], ["slot", "reward", "rt_ms", "response_onset", "feedback_onset"]] = np.nan

    table.insert(1, "block", pd.factorize(table.pop("block_code_number"))[0])
    table.insert(2, "trial", table.groupby("block").cumcount())
    table.insert(3, "choice", (table.pop("slot") - 1).astype("Int64"))
    return table.drop(columns="marker_slot")


def run(subject: str) -> None:
    table = build_trial_table(subject, read_events(subject))
    table.to_csv(config.subject_dir(subject) / "trials.csv", index=False)
    config.write_log(subject, "events", {
        "n_trials": len(table),
        "n_blocks": int(table["block"].nunique()),
        "n_missed": int(table["missed"].sum()),
    })
