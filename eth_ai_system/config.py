from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    data_path: Path | str
    stop_atr: float = 1.8
    take_atr: float = 3.6
    max_hold_bars: int = 96
    min_label_r: float = 0.1
    prob_threshold: float = 0.55
    pred_r_threshold: float = 0.15
    risk_pct: float = 0.01
    max_leverage: float = 3.0
    start: str | None = None
    end: str | None = None
    out_dir: Path | str = field(default_factory=lambda: Path("outputs"))

    def __post_init__(self) -> None:
        self.data_path = Path(self.data_path)
        self.out_dir = Path(self.out_dir)
