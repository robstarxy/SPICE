"""Campbell et al.: three-armed bandit with alcohol and non-alcohol cues (OpenNeuro ds004595)."""

from eegprep.settings import ROOT, Settings

SETTINGS = Settings(
    name="campbell",
    line_freq=60.0,
    ica_band=(1.0, 100.0),
    final_band=(0.1, 20.0),         # as Campbell et al.
    epoch_window=(-0.5, 1.0),       # as Campbell et al.
    baseline=(-0.2, 0.0),           # as the authors' scripts
    variants=("blink",),            # add "brain" for a sensitivity analysis (~5 GB more)
    n_options=3,
    reward_scale=1.0,
    label_highpass=1.0,             # unchanged: ICLabel input band 1-100 Hz
    bad_channel_runs=10,            # unchanged: the 5-run, capped setting is the Naveilhan authors'
    bad_channel_min_flags=5,
    bad_channel_max=10_000,         # no cap
)

DATA_DIR = ROOT.parent / "campbell_2023_data"
BIDS_DIR = DATA_DIR / "ds004595"                    # git-annex clone: events and pointers
RAW_DIR = DATA_DIR / "raw"                          # downloaded recordings (download.py)
TASK = "ThreeArmedBandit"

# Recordings
RAW_SFREQ = 500.0
CLEAN_SFREQ = 250.0
CROP_MARGIN = 5.0                                   # s kept before/after the task
REFERENCE_CHANNEL = "CPz"                           # recording reference, recovered
EYE_CHANNELS = ("Above Eye", "Below Eye")           # VEOG = above - below
DROPPED_CHANNELS = ("Left Mastoid", "Right Mastoid", "EKG", "AudioOutput", "Empty")
N_EEG_CHANNELS = 60                                 # 59 recorded scalp channels + CPz

# Channels the authors interpolated by hand (APPLE_GC_Bandit.m), by original ID
KNOWN_BAD_CHANNELS = {
    "10615": ("O2",),
    "10624": ("O2",),
    "10625": ("O1", "Pz"),
    "10634": ("O1",),
    "10636": ("Pz",),
}

# Trigger codes (BEH_EXPLAIN.m); positions on screen: 1 = left, 2 = right, 3 = up
CUE_POSITIONS = {101: (1, 2, 3), 102: (1, 3, 2), 103: (2, 1, 3),    # positions of
                 104: (2, 3, 1), 105: (3, 1, 2), 106: (3, 2, 1)}    # options A, B, C
BUTTON_POSITION = {3: 1, 2: 2, 4: 3}                # button code -> position
NO_RESPONSE = 99
FEEDBACK_REWARD = {200: 0, 201: 1}
NO_RESPONSE_FEEDBACK = 199

# Task structure: pauses follow trials 80, 160 and 240
N_TRIALS = 350
BLOCK_STARTS = (0, 80, 160, 240)
PAUSE_GAP = 8.0                                     # s between cues that counts as a pause
