"""Naveilhan et al. (2026): four-armed restless bandit."""

from eegprep.settings import ROOT, Settings

SETTINGS = Settings(
    name="naveilhan",
    line_freq=50.0,
    ica_band=(1.5, 100.0),          # 100 Hz low-pass: ICLabel's expected input
    final_band=(0.3, 40.0),
    epoch_window=(-0.4, 0.8),       # as Naveilhan et al.
    baseline=(-0.2, 0.0),
    variants=("brain", "artifact"),
    n_options=4,
    reward_scale=100.0,
)

# Recordings
RAW_DIR = ROOT.parent / "mjhn7-osfstorage-archive" / "Raw_data"
RAW_SFREQ = 250.0
EOG_CHANNEL = "EOG"
N_EEG_CHANNELS = 63
CROP_MARGIN = 5.0                                   # s kept before/after the task

# Marker codes of the recordings
CHOICE_ONSET = "9"                                  # named "Answer" in the files
RESPONSE_SLOT = {"1": 1, "3": 2, "5": 3, "7": 4}    # response, chosen slot
FEEDBACK_SLOT = {"2": 1, "4": 2, "6": 3, "8": 4}    # payoff onset, chosen slot
NO_RESPONSE = "11"
BLOCK_START = "10"
BREAK_START = "13"
GAME_BLOCK = "game"                                 # other blockCode: "demo" (practice)
