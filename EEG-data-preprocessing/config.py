"""Paths, parameters and small shared helpers of the preprocessing pipeline."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT.parent / "mjhn7-osfstorage-archive" / "Raw_data"
OUTPUT_DIR = ROOT / "output"
ANNOTATION_DIR = ROOT / "annotations"  # optional manual marks: <subject>.txt (MNE format)

SEED = 42
RAW_SFREQ = 250.0
LINE_FREQ = 50.0
EOG_CHANNEL = "EOG"
N_EEG_CHANNELS = 63

# Marker codes of the recordings
CHOICE_ONSET = "9"                                  # named "Answer" in the files
RESPONSE_SLOT = {"1": 1, "3": 2, "5": 3, "7": 4}    # response, chosen slot
FEEDBACK_SLOT = {"2": 1, "4": 2, "6": 3, "8": 4}    # payoff onset, chosen slot
NO_RESPONSE = "11"
BLOCK_START = "10"
BREAK_START = "13"
GAME_BLOCK = "game"                                 # other blockCode: "demo" (practice)

CROP_MARGIN = 5.0                                   # s kept before/after the task

# Automatic marking of gross artifacts (replaces visual inspection)
ARTIFACT_WINDOW = 1.0                               # s
ARTIFACT_STEP = 0.5                                 # s
ARTIFACT_BAND = (1.0, 40.0)                         # Hz, detection copy only
ARTIFACT_Z = 5.0                                    # robust z of median-channel peak-to-peak

# Bad channels (Naveilhan et al.: correlation < 0.8 for > 50 % of the recording,
# 10 repetitions, rejected if flagged in >= 50 % of them)
BAD_CHANNEL_CORRELATION = 0.8
BAD_CHANNEL_FRACTION = 0.5
BAD_CHANNEL_RUNS = 10
BAD_CHANNEL_MIN_FLAGS = 5

# ICA
ICA_BAND = (1.5, 100.0)                             # 100 Hz low-pass: ICLabel's expected input
ICA_REJECT_UV = 500.0                               # peak-to-peak per window, ICA fit only
ICA_MAX_ITER = 1000
ARTIFACT_LABELS = ("eye blink", "heart beat", "muscle artifact")

# Final signal and epochs
FINAL_BAND = (0.3, 40.0)
FINAL_SFREQ = 128.0
EPOCH_WINDOW = (-0.4, 0.8)                          # s, as Naveilhan et al.
MODEL_WINDOW = (-0.2, 0.8)                          # s, EEGNet input (128 samples)
BASELINE = (-0.2, 0.0)

VARIANTS = ("brain", "artifact")                    # brain-only / eye, heart, muscle removed

# Quality control
MIDFRONTAL = ("FCz", "FC1", "FC2", "Fz", "F1", "F2")
REWP_WINDOW = (0.25, 0.35)                          # s
THETA_FREQS = (4.0, 5.0, 6.0, 7.0, 8.0)
LEAKAGE_PERMUTATIONS = 200


def subject_dir(subject: str) -> Path:
    path = OUTPUT_DIR / subject
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_log(subject: str, stage: str, content: dict) -> None:
    with open(subject_dir(subject) / f"log_{stage}.json", "w") as file:
        json.dump(content, file, indent=2)


def read_log(subject: str, stage: str) -> dict:
    with open(subject_dir(subject) / f"log_{stage}.json") as file:
        return json.load(file)
