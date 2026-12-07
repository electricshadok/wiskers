from collections.abc import Callable, Iterable
from itertools import islice
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.fabric import Fabric
from torch.optim import Adam

from wiskers.data.datamodule import TrajectoryDataModule
from wiskers.nn.wm.world_models.controller import Controller
from wiskers.nn.wm.world_models.mdn_rnn import MDNRNN


class WorldModels(nn.Module):
    """
    World Models algorithm module (Ha & Schmidhuber, 2018).

    Architecture:
        V  - Vision model: a VAE that encodes observations into a compact
             latent vector z_t. The encoder is frozen during Stage 2;
             only the M model is trained here.
        M  - Memory model: an MDN-RNN that learns the transition dynamics
             p(z_{t+1} | z_t, a_t, h_t) in latent space.
        C  - Controller: a single linear layer that maps (z_t, h_t) -> a_t.
             Optimised separately (e.g. CMA-ES), not trained here.

    Training pipeline (3 stages):
        Stage 1 - Train VAE on raw observations (see AEModule / VAEModule).
        Stage 2 - Freeze VAE encoder; train MDN-RNN on encoded sequences.
        Stage 3 - Freeze V + M; optimise Controller with CMA-ES in-dream.

    Args:
        encoder (nn.Module): Frozen VAE encoder  z = encoder(x).
        decoder (nn.Module): VAE decoder  x^ = decoder(z). Kept for
            dream rollouts; not trained here.
        mdn_rnn (MDNRNN): Memory model to train.
        controller (Controller): Controller (C). Stored for reference /
            dream rollouts; weights are not updated by this module.
        learning_rate (float): Learning rate for the MDN-RNN optimiser.
    """

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        mdn_rnn: MDNRNN,
        controller: Controller,
        learning_rate: float = 1e-3,
    ) -> None:
        super().__init__()

        # V model — frozen; provides latent codes z_t
        self.encoder = encoder
        self.decoder = decoder
        for param in self.encoder.parameters():
            param.requires_grad_(False)
        for param in self.decoder.parameters():
            param.requires_grad_(False)

        # M model — trained by this module
        self.mdn_rnn = mdn_rnn

        # C model — stored but not trained here
        self.controller = controller
        for param in self.controller.parameters():
            param.requires_grad_(False)

        self.learning_rate = learning_rate

    def forward(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = batch["obs"]["render"]  # [B, T + 1, C, H, W]
        action = batch["action"]  # [B, T, A]
        done = batch["done"]  # [B, T, 1]
        B, T1 = obs.shape[:2]

        # Encode observations with the frozen V model
        with torch.no_grad():
            z = self.encoder(obs.flatten(0, 1)).view(B, T1, -1)  # [B, T + 1, Z]

        # Predict z_{t+1} from (z_t, a_t)
        pi, mu, sigma, done_pred, _ = self.mdn_rnn(z[:, :-1], action.float())
        mdn_loss = MDNRNN.mdn_loss(pi, mu, sigma, z[:, 1:])
        done_loss = F.binary_cross_entropy(done_pred, done)
        loss = mdn_loss + done_loss
        return loss, mdn_loss, done_loss

    def configure_optimizers(self) -> Adam:
        return Adam(self.mdn_rnn.parameters(), lr=self.learning_rate)

    def _run_eval_loop(
        self,
        fabric: Fabric,
        model: nn.Module,
        loader: Iterable[Any],
        limit_batches: int | None,
        stage: str,
        step: int | None = None,
    ) -> dict[str, float]:
        model.eval()
        total_loss = 0.0
        total_mdn_loss = 0.0
        total_done_loss = 0.0
        n = 0

        with torch.no_grad():
            for batch in islice(loader, limit_batches):
                loss, mdn_loss, done_loss = model(batch)
                total_loss += loss.item()
                total_mdn_loss += mdn_loss.item()
                total_done_loss += done_loss.item()
                n += 1

        if n == 0:
            return {}

        metrics = {
            f"{stage}_loss": total_loss / n,
            f"{stage}_mdn_loss": total_mdn_loss / n,
            f"{stage}_done_loss": total_done_loss / n,
        }
        fabric.log_dict(metrics, step=step)
        return metrics

    def fit(
        self,
        fabric: Fabric,
        datamodule: TrajectoryDataModule,
        max_epochs: int = 1,
        limit_train_batches: int | None = None,
        limit_val_batches: int | None = None,
        log_every_n_steps: int = 10,
        on_epoch_end: Callable[[int, dict[str, float], dict[str, Any]], bool] | None = None,
        on_step_end: Callable[[int], None] | None = None,
    ) -> dict[str, float]:
        datamodule.setup("fit")
        optimizer = self.configure_optimizers()
        model, optimizer = fabric.setup(self, optimizer)
        train_loader: Iterable[Any] = fabric.setup_dataloaders(datamodule.train_dataloader())
        val_loader: Iterable[Any] = fabric.setup_dataloaders(datamodule.val_dataloader())

        fabric.print(
            f"[WorldModels] device={fabric.device} | max_epochs={max_epochs} | "
            f"train_batches={limit_train_batches} | val_batches={limit_val_batches}"
        )

        global_step = 0
        last_metrics: dict[str, float] = {}

        for epoch in range(max_epochs):
            self.encoder.eval()
            self.decoder.eval()
            self.controller.eval()
            self.mdn_rnn.train()

            total_loss = 0.0
            total_mdn_loss = 0.0
            total_done_loss = 0.0
            n_train = 0

            for batch in islice(train_loader, limit_train_batches):
                optimizer.zero_grad()
                loss, mdn_loss, done_loss = model(batch)
                fabric.backward(loss)
                optimizer.step()

                global_step += 1
                loss_val = loss.item()
                mdn_val = mdn_loss.item()
                done_val = done_loss.item()
                total_loss += loss_val
                total_mdn_loss += mdn_val
                total_done_loss += done_val
                n_train += 1

                if log_every_n_steps > 0 and global_step % log_every_n_steps == 0:
                    fabric.log_dict(
                        {
                            "train_loss": loss_val,
                            "train_mdn_loss": mdn_val,
                            "train_done_loss": done_val,
                        },
                        step=global_step,
                    )

                if on_step_end is not None:
                    on_step_end(global_step)

            train_metrics: dict[str, float] = {}
            if n_train > 0:
                train_metrics = {
                    "train_loss": total_loss / n_train,
                    "train_mdn_loss": total_mdn_loss / n_train,
                    "train_done_loss": total_done_loss / n_train,
                }

            val_metrics = self._run_eval_loop(
                fabric,
                model,
                val_loader,
                limit_batches=limit_val_batches,
                stage="val",
                step=global_step,
            )
            epoch_metrics = {**train_metrics, **val_metrics}
            last_metrics = epoch_metrics
            summary = " | ".join(f"{k}={v:.4f}" for k, v in epoch_metrics.items())
            fabric.print(f"[WorldModels] epoch {epoch + 1}/{max_epochs} | step={global_step} | {summary}")

            if on_epoch_end is not None:
                state = {
                    "model": model,
                    "optimizer": optimizer,
                    "epoch": epoch,
                    "global_step": global_step,
                }
                if on_epoch_end(epoch, epoch_metrics, state):
                    break

        return last_metrics

    def evaluate(
        self,
        fabric: Fabric,
        datamodule: TrajectoryDataModule,
        limit_test_batches: int | None = None,
        stage: str = "test",
    ) -> dict[str, float]:
        datamodule.setup("test")
        model = fabric.setup_module(self)
        test_loader: Iterable[Any] = fabric.setup_dataloaders(datamodule.test_dataloader())
        metrics = self._run_eval_loop(
            fabric,
            model,
            test_loader,
            limit_batches=limit_test_batches,
            stage=stage,
        )
        if metrics:
            summary = " | ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            fabric.print(f"[WorldModels] {stage} | {summary}")
        return metrics
