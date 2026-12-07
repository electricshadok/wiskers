import os
from typing import Any

from lightning.fabric import Fabric


class BestCheckpointer:
    """Save the best Fabric checkpoint according to a monitored scalar metric."""

    def __init__(self, dirpath: str, monitor: str = "val_loss", mode: str = "min") -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"Checkpoint mode must be 'min' or 'max', got {mode!r}.")
        self.dirpath = dirpath
        self.monitor = monitor
        self.mode = mode
        self.best_score: float | None = None
        self.best_model_path: str = ""

    def _is_better(self, score: float) -> bool:
        if self.best_score is None:
            return True
        return score < self.best_score if self.mode == "min" else score > self.best_score

    def step(self, fabric: Fabric, epoch: int, metrics: dict[str, float], state: dict[str, Any]) -> bool:
        """Save checkpoint if ``metrics[self.monitor]`` improved; return True when saved."""
        score = metrics.get(self.monitor)
        if score is None or not self._is_better(score):
            return False

        safe_monitor = self.monitor.replace("/", "_")
        ckpt_path = os.path.join(self.dirpath, f"best-epoch={epoch:02d}-{safe_monitor}={score:.4f}.ckpt")
        prev_path = self.best_model_path
        fabric.save(ckpt_path, state)
        if fabric.is_global_zero and prev_path and prev_path != ckpt_path and os.path.exists(prev_path):
            os.remove(prev_path)
        self.best_score = score
        self.best_model_path = ckpt_path
        return True


class EarlyStopper:
    """Stop training when a monitored metric stops improving for ``patience`` epochs."""

    def __init__(
        self,
        monitor: str = "val_loss",
        mode: str = "min",
        patience: int = 5,
        min_delta: float = 0.0,
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"EarlyStopper mode must be 'min' or 'max', got {mode!r}.")
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.best_score: float | None = None
        self.bad_epochs = 0

    def step(self, metrics: dict[str, float]) -> bool:
        """Update patience state from ``metrics`` and return True if training should stop."""
        score = metrics.get(self.monitor)
        if score is None:
            return False

        if self.best_score is None:
            improved = True
        elif self.mode == "min":
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)

        if improved:
            self.best_score = score
            self.bad_epochs = 0
            return False

        self.bad_epochs += 1
        return self.bad_epochs >= self.patience
