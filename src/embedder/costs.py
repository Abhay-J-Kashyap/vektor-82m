"""GPU cost tracking: every run knows what it has spent and logs it to a CSV."""

from __future__ import annotations

import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

def _rates_file() -> Path:
    # Repo checkout (src layout) first; then the working directory (Modal/Docker copy configs/ next to the code).
    for candidate in (Path(__file__).resolve().parents[2] / "configs" / "costs.yaml",
                      Path.cwd() / "configs" / "costs.yaml"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("configs/costs.yaml not found next to the package or in the working directory")


GPU_RATES: dict[str, float] = yaml.safe_load(_rates_file().read_text())["gpu_rates"]

_HEADER = ["run_id", "gpu", "seconds", "usd", "status", "utc_timestamp"]


class CostTracker:
    """Tracks wall-clock time since creation and converts it to dollars at the GPU's hourly rate."""

    def __init__(self, gpu: str, log_path: Path, run_id: str):
        if gpu not in GPU_RATES:
            raise KeyError(f"unknown GPU {gpu!r}; add it to configs/costs.yaml")
        self.gpu = gpu
        self.rate = GPU_RATES[gpu]
        self.log_path = Path(log_path)
        self.run_id = run_id
        self._start = time.monotonic()
        self.finished = False

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self._start

    def spent_usd(self) -> float:
        return self.elapsed_seconds() / 3600.0 * self.rate

    def finish(self, status: str) -> None:
        self.finished = True
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.exists() or self.log_path.stat().st_size == 0
        with self.log_path.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(_HEADER)
            w.writerow([
                self.run_id,
                self.gpu,
                f"{self.elapsed_seconds():.0f}",
                f"{self.spent_usd():.4f}",
                status,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ])
