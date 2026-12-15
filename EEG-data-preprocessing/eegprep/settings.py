"""Parameters of one dataset's pipeline, and where its outputs go (standard library only)."""

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, kw_only=True)
class Settings:
    """Fields without a default differ between studies; each dataset has to state them."""

    name: str                           # also the folder name under output/ and annotations/

    # Signal
    line_freq: float                    # Hz
    ica_band: tuple[float, float]       # Hz, copy used to fit the ICA (its upper edge also limits the labelling copy)
    final_band: tuple[float, float]     # Hz
    epoch_window: tuple[float, float]   # s around the event
    baseline: tuple[float, float]       # s
    # Reconstructions written per subject, the first one is the main analysis:
    # "brain" = brain components only, "artifact" = eye, heart and muscle removed,
    # "blink" = eye blinks removed (ICLabel "eye blink" that also follows the EOG)
    variants: tuple[str, ...]

    # Task
    n_options: int
    reward_scale: float                 # payoffs are divided by this to lie in [0, 1]

    # EEGNet input
    final_sfreq: float = 128.0
    model_window: tuple[float, float] = (-0.2, 0.8)   # s, end exclusive

    # Automatic marking of gross artifacts (replaces visual inspection)
    artifact_window: float = 1.0        # s
    artifact_step: float = 0.5          # s
    artifact_band: tuple[float, float] = (1.0, 40.0)  # Hz, detection copy only
    artifact_z: float = 5.0             # robust z of median-channel peak-to-peak

    # Line noise (Zapline-Plus style): peak searched within +-line_search of line_freq, DSS
    # components removed until the peak is at most line_noise_target times its flanks
    line_search: float = 0.5            # Hz
    line_noise_target: float = 1.05
    line_noise_max_components: int = 5

    # Bad channels, as in the authors' bemobil config: correlation < 0.8 for > 50 % of
    # the recording, 5 repetitions, rejected if flagged in >= 50 % of them (3 of 5),
    # at most about 1/5 of the 64 channels (the flag threshold rises to keep to this)
    bad_channel_correlation: float = 0.8
    bad_channel_fraction: float = 0.5
    bad_channel_runs: int = 5
    bad_channel_min_flags: int = 3
    bad_channel_max: int = 13

    # ICA
    # ICLabel input: None = no high-pass (the authors' bemobil setting; a high-pass makes ICLabel
    # call many components muscle), otherwise the high-pass edge in Hz
    label_highpass: float | None = None
    ica_reject_uv: float = 500.0        # peak-to-peak per window, ICA fit only
    ica_max_iter: int = 1000
    blink_min_eog_correlation: float = 0.3  # "blink" variant only

    # Quality control
    midfrontal: tuple[str, ...] = ("FCz", "FC1", "FC2", "Fz", "F1", "F2")
    rewp_window: tuple[float, float] = (0.25, 0.35)   # s
    theta_freqs: tuple[float, ...] = (4.0, 5.0, 6.0, 7.0, 8.0)
    leakage_permutations: int = 200

    seed: int = 42

    @property
    def output_dir(self) -> Path:
        return ROOT / "output" / self.name

    @property
    def annotation_dir(self) -> Path:
        """Optional manual marks: <subject>.txt (MNE format)."""
        return ROOT / "annotations" / self.name

    def subject_dir(self, subject: str) -> Path:
        path = self.output_dir / subject
        path.mkdir(parents=True, exist_ok=True)
        return path

    def log_path(self, subject: str, stage: str) -> Path:
        return self.output_dir / subject / f"log_{stage}.json"

    def write_log(self, subject: str, stage: str, content: dict) -> None:
        self.subject_dir(subject)
        with open(self.log_path(subject, stage), "w") as file:
            json.dump(content, file, indent=2)

    def read_log(self, subject: str, stage: str) -> dict:
        with open(self.log_path(subject, stage)) as file:
            return json.load(file)
