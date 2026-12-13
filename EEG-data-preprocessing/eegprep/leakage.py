"""Leakage checks: what do the feedback epochs (EEG, EOG) reveal about choices?"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from eegprep.settings import Settings
from eegprep.study import Study

N_TIME_BINS = 8


def binned_features(data: np.ndarray) -> np.ndarray:
    """Average each channel in time bins: (trials, channels, times) -> (trials, features).

    The features are standardised and divided by sqrt(n_features), so that EEG and
    EOG carry the same total variance and are penalised alike despite their size.
    """
    bins = np.array_split(data, N_TIME_BINS, axis=2)
    features = np.concatenate([b.mean(axis=2) for b in bins], axis=1)
    features = (features - features.mean(0)) / (features.std(0) + 1e-12)
    return features / np.sqrt(features.shape[1])


def behaviour_features(trials: pd.DataFrame, settings: Settings) -> np.ndarray:
    """What is known after trial t without EEG: choice, payoff, last seen payoff per option."""
    n_options = settings.n_options
    choice = trials["choice"].fillna(-1).astype(int).to_numpy()
    reward = trials["reward"].fillna(0).to_numpy() / settings.reward_scale
    onehot = np.eye(n_options + 1)[choice][:, :n_options]  # missed (-1): all zeros
    last_seen = np.full((len(trials), n_options), 0.5)
    state, block = np.full(n_options, 0.5), None
    for i, (b, c, r) in enumerate(zip(trials["block"], choice, reward)):
        if b != block:
            state, block = np.full(n_options, 0.5), b
        if c >= 0:
            state[c] = r
        last_seen[i] = state
    return np.column_stack([onehot, onehot * reward[:, None], reward, last_seen])


def cross_validated(features: np.ndarray, target: np.ndarray, blocks: np.ndarray) -> tuple[float, float]:
    """Leave-one-block-out (accuracy, mean log likelihood)."""
    correct, likelihood = [], []
    for block in np.unique(blocks):
        train, test = blocks != block, blocks == block
        model = LogisticRegression(max_iter=2000).fit(features[train], target[train])
        probability = model.predict_proba(features[test])
        correct.extend(model.classes_[probability.argmax(1)] == target[test])
        column = np.searchsorted(model.classes_, target[test])
        likelihood.extend(np.log(probability[np.arange(test.sum()), column] + 1e-12))
    return float(np.mean(correct)), float(np.mean(likelihood))


def permutation_p(observed: float, null: list[float]) -> float:
    return float((1 + np.sum(np.asarray(null) >= observed)) / (1 + len(null)))


def shift_within_blocks(values: np.ndarray, blocks: np.ndarray, rng) -> np.ndarray:
    """Circular shift inside each block: keeps runs of choices and block frequencies."""
    shifted = values.copy()
    for block in np.unique(blocks):
        rows = np.flatnonzero(blocks == block)
        shifted[rows] = np.roll(values[rows], rng.integers(1, len(rows)))
    return shifted


def current_choice(signal: np.ndarray, trials: pd.DataFrame, settings: Settings, rng) -> dict:
    keep = (~trials["missed"] & ~trials["eeg_missing"]).to_numpy()
    features, blocks = signal[keep], trials["block"].to_numpy()[keep]
    target = trials["choice"].to_numpy()[keep].astype(int)
    accuracy, _ = cross_validated(features, target, blocks)
    null = [cross_validated(features, shift_within_blocks(target, blocks, rng), blocks)[0]
            for _ in range(settings.leakage_permutations)]
    return {"accuracy": accuracy, "chance": float(np.mean(null)), "p": permutation_p(accuracy, null)}


def next_choice(signal: np.ndarray, trials: pd.DataFrame, settings: Settings, rng) -> dict:
    """Gain of adding the signal to the behaviour-only prediction of the next choice.

    The null shuffles the signal among trials with the same block and current choice.
    """
    block, choice = trials["block"].to_numpy(), trials["choice"].fillna(-1).to_numpy().astype(int)
    keep = np.append(block[1:] == block[:-1], False)
    keep &= (choice >= 0) & (np.append(choice[1:], -1) >= 0) & ~trials["eeg_missing"].to_numpy()
    rows = np.flatnonzero(keep)
    target, blocks = choice[rows + 1], block[rows]
    base = behaviour_features(trials, settings)[rows]
    features = signal[rows]

    base_accuracy, base_likelihood = cross_validated(base, target, blocks)
    accuracy, likelihood = cross_validated(np.hstack([base, features]), target, blocks)
    groups = [np.flatnonzero((blocks == b) & (choice[rows] == c))
              for b in np.unique(blocks) for c in range(settings.n_options)]
    null = []
    for _ in range(settings.leakage_permutations):
        order = np.arange(len(rows))
        for group in groups:
            order[group] = rng.permutation(group)
        null.append(cross_validated(np.hstack([base, features[order]]), target, blocks)[1] - base_likelihood)
    gain = likelihood - base_likelihood
    return {"accuracy": accuracy, "behaviour_accuracy": base_accuracy, "log_likelihood_gain": gain,
            "gain_over_null": float(gain - np.mean(null)), "p": permutation_p(gain, null)}


def run(study: Study, subject: str) -> None:
    settings = study.settings
    folder = settings.subject_dir(subject)
    trials = pd.read_csv(folder / "trials.csv")
    result = {}
    for variant in settings.variants:
        with np.load(folder / f"epochs_feedback_{variant}.npz") as file:
            after = file["times"] >= 0
            signals = {f"eeg_{variant}": binned_features(file["eeg"][:, :, after])}
            if variant == settings.variants[0]:
                signals["eog"] = binned_features(file["eog"][:, :, after])
        for name, signal in signals.items():
            rng = np.random.default_rng(settings.seed)
            result[name] = {"current_choice": current_choice(signal, trials, settings, rng),
                            "next_choice": next_choice(signal, trials, settings, rng)}
    settings.write_log(subject, "leakage", result)
