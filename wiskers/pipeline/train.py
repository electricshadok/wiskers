import argparse
import os
import pathlib
import sys
from contextlib import nullcontext
from typing import Any

import torch
from hydra.utils import instantiate
from lightning.fabric import Fabric, seed_everything
from lightning.fabric.loggers import TensorBoardLogger
from lightning.fabric.utilities.rank_zero import rank_zero_only
from omegaconf import OmegaConf
from safetensors.torch import save_model
from torch.profiler import ProfilerActivity

from wiskers.pipeline.callbacks import BestCheckpointer, EarlyStopper
from wiskers.pipeline.config import load_config


_ANSI_BOLD_RED = "\033[1;31m"
_ANSI_RESET = "\033[0m"


def _build_profiler(enabled: bool, fabric: Fabric, log_dir: str) -> Any:
    """Return an active ``torch.profiler.profile`` or a ``nullcontext`` when disabled."""
    if not enabled:
        return nullcontext()

    activities = [ProfilerActivity.CPU]
    if fabric.device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    return torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(log_dir),
        record_shapes=True,
    )


class TrainCLI:
    """
    Training pipeline CLI powered by Lightning Fabric.

    Supports lightweight ``fast_dev_run`` sanity checks (no logging, checkpointing,
    evaluation, or export) as well as full experiment runs with TensorBoard logging,
    best checkpointing, early stopping, opt-in profiling, evaluation, and safetensors export.

    Args:
        config_name (str): Configuration name (e.g. 'training/wm_car_racing') or path.
        config_path (str): Root configuration directory (default: 'configs').
        overrides (Optional[List[str]]): CLI configuration overrides.
    """

    def __init__(
        self,
        config_name: str,
        config_path: str = "./configs",
        overrides: list[str] | None = None,
    ) -> None:
        self.config = load_config(config_name, config_path=config_path, overrides=overrides)
        seed_everything(seed=self.config.seed, workers=True)

        self.model = instantiate(self.config.algorithm, _convert_="all")
        self.datamodule = instantiate(self.config.data_module, _convert_="all")
        self.logger: TensorBoardLogger | None = None
        self.checkpointer: BestCheckpointer | None = None
        self.early_stopper: EarlyStopper | None = None

    def _close_collector(self) -> None:
        collector = getattr(self.datamodule, "collector", None)
        if collector is not None:
            collector.close()

    def _build_fabric(self, loggers: Any = None) -> Fabric:
        fabric_args = dict(self.config.get("fabric", {}))
        fabric = Fabric(loggers=loggers, **fabric_args)
        fabric.launch()
        if fabric.device.type == "cpu":
            msg = "[TrainCLI] Running on CPU (set fabric.accelerator='auto' to use GPU/MPS when available)."
            if sys.stdout.isatty():
                msg = f"{_ANSI_BOLD_RED}{msg}{_ANSI_RESET}"
            fabric.print(msg)
        return fabric

    @rank_zero_only
    def _prepare_run_directory(self, log_dir: pathlib.Path) -> None:
        checkpoint_dir = log_dir / "checkpoints"
        conflict = f"Run artifacts already exist in {log_dir}. Choose a new tensor_board_logger.version."
        if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
            raise FileExistsError(conflict)

        log_dir.mkdir(parents=True, exist_ok=True)
        # Claim the version even when two runs start at the same time.
        try:
            with (log_dir / "config.yaml").open("x", encoding="utf-8") as snapshot:
                OmegaConf.save(self.config, snapshot)
        except FileExistsError as exc:
            raise FileExistsError(conflict) from exc
        checkpoint_dir.mkdir(exist_ok=True)

    def _setup_logging_and_checkpointing(self) -> None:
        """Set up TensorBoard logger, config snapshot, checkpointer, and early stopper."""
        logger = TensorBoardLogger(**self.config.tensor_board_logger)
        self._prepare_run_directory(pathlib.Path(logger.log_dir))
        self.logger = logger
        checkpoint_dir = os.path.join(logger.log_dir, "checkpoints")

        training_cfg = self.config.training
        monitor = str(training_cfg.get("checkpoint_monitor", "val_loss"))
        mode = str(training_cfg.get("checkpoint_mode", "min"))
        self.checkpointer = BestCheckpointer(dirpath=checkpoint_dir, monitor=monitor, mode=mode)

        if training_cfg.get("early_stopping", False):
            self.early_stopper = EarlyStopper(
                monitor=monitor,
                mode=mode,
                patience=int(training_cfg.get("early_stopping_patience", 5)),
                min_delta=float(training_cfg.get("early_stopping_min_delta", 0.0)),
            )

    def _export_models(self) -> None:
        """Exports best model checkpoint to safetensors if configured."""
        if not self.config.export_safetensors:
            return
        assert self.checkpointer is not None
        best_model_path = self.checkpointer.best_model_path
        if not best_model_path:
            return

        best_ckpt = torch.load(best_model_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(best_ckpt["model"])

        st_path = pathlib.Path(best_model_path).with_suffix(".safetensors")
        save_model(self.model, str(st_path))
        print(f"Saved {st_path}")

    def run(self, fast_dev_run: bool = False, quick_run: bool = False) -> Fabric:
        """
        Runs training (and optional evaluation/export when ``fast_dev_run=False``).

        Args:
            fast_dev_run (bool): If True, runs a single-epoch, single-batch sanity check without pipeline overhead.
            quick_run (bool): If True, runs a short training + eval pass with logging and export.

        Returns:
            Fabric: The Lightning Fabric instance.
        """
        if fast_dev_run:
            fabric = self._build_fabric(loggers=None)
            try:
                self.model.fit(
                    fabric,
                    self.datamodule,
                    max_epochs=1,
                    limit_train_batches=1,
                    limit_val_batches=1,
                    log_every_n_steps=1,
                )
            finally:
                self._close_collector()
            return fabric

        training_cfg = self.config.training

        max_epochs = 1 if quick_run else int(training_cfg.max_epochs)
        limit_train = 10 if quick_run else training_cfg.limit_train_batches
        limit_val = 5 if quick_run else training_cfg.limit_val_batches
        limit_test = 5 if quick_run else training_cfg.limit_test_batches
        log_every = int(training_cfg.log_every_n_steps)
        profile_enabled = bool(training_cfg.get("profile", False))

        def on_epoch_end(epoch: int, metrics: dict[str, float], state: dict[str, Any]) -> bool:
            assert self.checkpointer is not None
            self.checkpointer.step(fabric, epoch, metrics, state)
            if self.early_stopper is not None:
                return self.early_stopper.step(metrics)
            return False

        try:
            self._setup_logging_and_checkpointing()
            assert self.logger is not None
            fabric = self._build_fabric(loggers=[self.logger])
            with _build_profiler(profile_enabled, fabric, self.logger.log_dir) as prof:
                on_step_end = (lambda _step: prof.step()) if prof is not None else None
                self.model.fit(
                    fabric,
                    self.datamodule,
                    max_epochs=max_epochs,
                    limit_train_batches=limit_train,
                    limit_val_batches=limit_val,
                    log_every_n_steps=log_every,
                    on_epoch_end=on_epoch_end,
                    on_step_end=on_step_end,
                )
            evaluate_fn = getattr(self.model, "evaluate", None)
            if callable(evaluate_fn):
                evaluate_fn(fabric, self.datamodule, limit_test_batches=limit_test)
            self._export_models()
        finally:
            self._close_collector()
        return fabric


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run training with Hydra configuration.")
    parser.add_argument(
        "--config-path",
        type=str,
        default="./configs",
        help="Root directory for configurations (default: ./configs)",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Configuration name relative to config-path (e.g. training/wm_car_racing)",
    )
    parser.add_argument(
        "--fast_dev_run",
        action="store_true",
        help="Run a single batch to test configuration without pipeline",
    )
    parser.add_argument(
        "--quick_run",
        action="store_true",
        help="Run a short real training with pipeline + eval + export",
    )
    args, extra_args = parser.parse_known_args()

    cmd = TrainCLI(args.config, config_path=args.config_path, overrides=extra_args)
    cmd.run(fast_dev_run=args.fast_dev_run, quick_run=args.quick_run)
