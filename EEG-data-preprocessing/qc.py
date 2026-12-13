"""Quality report: per-subject numbers and ERPs, then a summary over all subjects."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

import config

CONDITIONS = ("high", "low")  # payoff above / not above the subject's median


def midfrontal_trials(subject: str):
    """(midfrontal ERP per trial in uV, times, {condition: trial mask})."""
    folder = config.subject_dir(subject)
    trials = pd.read_csv(folder / "trials.csv")
    with np.load(folder / "epochs_feedback_brain.npz") as file:
        eeg, times, missing = file["eeg"], file["times"], file["eeg_missing"]
        roi = np.isin(file["ch_names"], config.MIDFRONTAL)
    signal = eeg[:, roi].mean(axis=1)
    reward = trials["reward"].to_numpy()
    valid = ~missing & np.isfinite(reward)
    median = np.median(reward[valid])
    return signal, times, {"high": valid & (reward > median), "low": valid & (reward <= median)}


def theta_power(signal: np.ndarray) -> np.ndarray:
    """Trial-wise 4-8 Hz power (trials, times)."""
    power = mne.time_frequency.tfr_array_morlet(
        signal[:, None, :], config.FINAL_SFREQ, np.array(config.THETA_FREQS),
        n_cycles=3, output="power")
    return power[:, 0].mean(axis=1)


def sme(values: np.ndarray) -> float:
    """Standardized measurement error of a mean amplitude."""
    return float(values.std(ddof=1) / np.sqrt(len(values)))


def plot_conditions(path, times, erp: dict, theta: dict, title: str) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for axis, data, label in zip(axes, (erp, theta), ("Amplitude (uV)", "Theta power (uV^2)")):
        for condition in CONDITIONS:
            axis.plot(times * 1000, data[condition], label=f"{condition} payoff")
        axis.axvline(0, color="grey", linewidth=0.8)
        axis.set_xlabel("Time from feedback (ms)")
        axis.set_ylabel(label)
    axes[0].legend(frameon=False)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run(subject: str) -> None:
    signal, times, masks = midfrontal_trials(subject)
    power = theta_power(signal)
    window = (times >= config.REWP_WINDOW[0]) & (times <= config.REWP_WINDOW[1])
    erp = {c: signal[m].mean(axis=0) for c, m in masks.items()}
    theta = {c: power[m].mean(axis=0) for c, m in masks.items()}
    folder = config.subject_dir(subject)
    np.savez_compressed(folder / "erp.npz", times=times,
                        **{f"erp_{c}": erp[c] for c in CONDITIONS},
                        **{f"theta_{c}": theta[c] for c in CONDITIONS})
    plot_conditions(folder / "erp.png", times, erp, theta, f"{subject}: midfrontal ROI")
    config.write_log(subject, "qc", {
        "sme_high_uv": sme(signal[masks["high"]][:, window].mean(axis=1)),
        "sme_low_uv": sme(signal[masks["low"]][:, window].mean(axis=1)),
        "rewp_high_minus_low_uv": float(erp["high"][window].mean() - erp["low"][window].mean()),
    })


def summary_row(subject: str) -> dict:
    clean, ica = config.read_log(subject, "clean"), config.read_log(subject, "ica")
    epoch, quality = config.read_log(subject, "epoch"), config.read_log(subject, "qc")
    row = {
        "participant": subject,
        "n_interpolated": clean["n_interpolated"],
        "percent_marked_auto": clean["percent_marked_auto"],
        "percent_excluded_from_ica": ica["percent_excluded_from_fit"],
        "n_brain_components": ica["n_brain"],
        "n_trials_flagged": epoch["n_flagged"],
        **quality,
    }
    try:
        leakage = config.read_log(subject, "leakage")
    except FileNotFoundError:
        return row
    for signal, tests in leakage.items():
        row[f"{signal}_current_choice_accuracy"] = tests["current_choice"]["accuracy"]
        row[f"{signal}_current_choice_chance"] = tests["current_choice"]["chance"]
        row[f"{signal}_current_choice_p"] = tests["current_choice"]["p"]
        row[f"{signal}_next_choice_gain"] = tests["next_choice"]["gain_over_null"]
        row[f"{signal}_next_choice_p"] = tests["next_choice"]["p"]
    return row


def summarise(subjects: list[str]) -> pd.DataFrame:
    """Write qc_summary.csv and the grand-average figure of all finished subjects."""
    done = [s for s in subjects if (config.OUTPUT_DIR / s / "log_qc.json").exists()]
    table = pd.DataFrame([summary_row(s) for s in done])
    table.to_csv(config.OUTPUT_DIR / "qc_summary.csv", index=False)
    stored = [np.load(config.OUTPUT_DIR / s / "erp.npz") for s in done]
    erp = {c: np.mean([f[f"erp_{c}"] for f in stored], axis=0) for c in CONDITIONS}
    theta = {c: np.mean([f[f"theta_{c}"] for f in stored], axis=0) for c in CONDITIONS}
    plot_conditions(config.OUTPUT_DIR / "erp_grand_average.png", stored[0]["times"], erp, theta,
                    f"Grand average, midfrontal ROI (n = {len(done)})")
    return table
