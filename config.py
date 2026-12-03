"""Shared configuration — consistent parameters for preprocess and detect."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset dimensions and hyperparameters."""
    name: str               # Dataset name
    NR: int                 # Number of response channels (prediction targets)
    NC: int                 # Number of command channels (conditional inputs)
    NF: int                 # Total input dimension (GRU input = NR + NC + NEXTRA)
    NEXTRA: int             # Extra input channels (not prediction targets)
    hidden: int             # GRU hidden dimension
    target_hz: float        # Target sampling rate (Hz)
    hist_sec: float         # History window (seconds)
    win_sec: Tuple[float, float]  # Window statistic scales (seconds)

    @property
    def hist_len(self) -> int:
        return int(self.target_hz * self.hist_sec)

    @property
    def win_sizes(self) -> Tuple[int, int]:
        return (
            int(self.target_hz * self.win_sec[0]),
            int(self.target_hz * self.win_sec[1]),
        )

    @property
    def feature_dim(self) -> int:
        """Feature dimension after window statistics (NR × 2 statistics (mean, std) × 2 scales)."""
        return self.NR * 2 * len(self.win_sizes)

    def to_dict(self) -> dict:
        return {
            "name": self.name, "NR": self.NR, "NC": self.NC,
            "NF": self.NF, "NEXTRA": self.NEXTRA, "hidden": self.hidden,
            "target_hz": self.target_hz,
            "hist_sec": self.hist_sec,
            "win_sec": list(self.win_sec),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DatasetConfig":
        return cls(
            name=d["name"], NR=d["NR"], NC=d["NC"], NF=d["NF"],
            NEXTRA=d.get("NEXTRA", 0), hidden=d.get("hidden", 128),
            target_hz=d["target_hz"], hist_sec=d["hist_sec"],
            win_sec=tuple(d["win_sec"]),
        )


DATASETS = {
    "alfa": DatasetConfig(
        name="alfa",
        NR=13,      # IMU(6) + cmd-meas(4) + nav_err(3)
        NC=5,       # rc-out channels1-5
        NF=21,      # 13 + 5 + 3 (vfr_hud: throttle, altitude, climb)
        NEXTRA=3,   # vfr_hud channels at the end
        hidden=64,  # 39K samples cannot support 128
        target_hz=10.0,
        hist_sec=7.5,
        win_sec=(1.0, 3.0),
    ),
    "basic": DatasetConfig(
        name="basic",
        NR=40,   # 33 raw + 7 cmd-meas
        NC=7,    # ATT_Des(3) + RATE_Des(4)
        NF=47,   # 40 + 7, no extra
        NEXTRA=0,
        hidden=128,
        target_hz=10.0,
        hist_sec=7.5,
        win_sec=(1.0, 3.0),
    ),
}
