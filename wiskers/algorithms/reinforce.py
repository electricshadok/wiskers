from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn as nn
from lightning.fabric import Fabric
from tensordict import TensorDict
from torch.optim import Adam

from wiskers.algorithms.returns import compute_returns
from wiskers.controllers.protocol import Controller, validate_controller
from wiskers.data.collector import Collector
from wiskers.data.datamodule import TrajectoryDataModule
from wiskers.envs.action_spec import ActionSpec


@runtime_checkable
class TrainablePolicy(Controller, Protocol):
    """Controller exposing differentiable ``(log_prob, entropy)`` evaluation for policy gradients."""

    def evaluate(self, obs: TensorDict, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(log_prob, entropy)`` for ``action`` under ``obs``, each shaped ``(..., 1)``."""
        ...


class _RolloutController:
    """Adapter bridging a device-resident policy with the CPU-based ``Collector``."""

    def __init__(self, policy: Controller, device: torch.device) -> None:
        self._policy = policy
        self._device = device

    @property
    def action_spec(self) -> ActionSpec:
        return self._policy.action_spec

    def reset(self) -> None:
        self._policy.reset()

    def __call__(self, obs: TensorDict, step: int = 0) -> torch.Tensor:
        if self._device.type != "cpu":
            obs = obs.to(self._device)
        return self._policy(obs, step).detach().cpu()


class REINFORCE(nn.Module):
    """
    REINFORCE Monte Carlo policy gradient algorithm module (Williams, 1992).
    "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning"

    Supports pure REINFORCE (``baseline_momentum=None``) and an optional scalar
    moving-average baseline ``b`` (no neural critic) for variance reduction.

    Training objective (on-policy policy gradient):
        L = -E[log pi(a_t | s_t) * A_t] - ent_coef * E[H(pi(. | s_t))]
        where A_t = G_t (or G_t - b, optionally batch-normalized).

    Args:
        policy (nn.Module): Stochastic policy implementing :class:`TrainablePolicy`
            (e.g., ``InvertedPendulumNeuralPolicy``).
        learning_rate (float): Learning rate for the policy optimizer.
        gamma (float): Discount factor for Monte Carlo return computation.
        baseline_momentum (float | None): Exponential moving-average momentum in ``[0, 1)``
            for a scalar return baseline ``b``. ``None`` disables the baseline.
        normalize_returns (bool): If ``True``, standardize advantages per iteration.
        ent_coef (float): Entropy regularization bonus coefficient.
        max_grad_norm (float | None): Optional max gradient norm for clipping.
        eval_episodes (int): Number of deterministic evaluation episodes per epoch.
    """

    def __init__(
        self,
        policy: nn.Module,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        baseline_momentum: float | None = None,
        normalize_returns: bool = False,
        ent_coef: float = 0.0,
        max_grad_norm: float | None = 0.5,
        eval_episodes: int = 5,
    ) -> None:
        super().__init__()
        if not isinstance(policy, TrainablePolicy):
            raise TypeError(f"policy must implement TrainablePolicy, got {type(policy).__name__}.")
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}.")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}.")
        if baseline_momentum is not None and not 0.0 <= baseline_momentum < 1.0:
            raise ValueError(f"baseline_momentum must be in [0, 1) or None, got {baseline_momentum}.")
        if ent_coef < 0.0:
            raise ValueError(f"ent_coef must be non-negative, got {ent_coef}.")
        if max_grad_norm is not None and max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be positive or None, got {max_grad_norm}.")
        if eval_episodes < 0:
            raise ValueError(f"eval_episodes must be non-negative, got {eval_episodes}.")

        self.policy: nn.Module = policy
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.baseline_momentum = baseline_momentum
        self.normalize_returns = normalize_returns
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        self.eval_episodes = eval_episodes
        self._baseline: float | None = None

    @property
    def controller(self) -> Controller:
        """Expose the underlying policy as a ``Controller`` for ``PlayCLI``."""
        assert isinstance(self.policy, TrainablePolicy)
        return self.policy

    def forward(self, obs: TensorDict, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate ``(log_prob, entropy)`` for a batch of ``(obs, actions)``."""
        assert isinstance(self.policy, TrainablePolicy)
        return self.policy.evaluate(obs, actions)

    def configure_optimizers(self) -> Adam:
        return Adam(self.policy.parameters(), lr=self.learning_rate)

    def _compute_advantages(self, returns: torch.Tensor) -> torch.Tensor:
        if self.baseline_momentum is not None:
            batch_mean = float(returns.mean().item())
            if self._baseline is None:
                self._baseline = batch_mean
                advantages = returns - self._baseline
            else:
                advantages = returns - self._baseline
                self._baseline = (
                    self.baseline_momentum * self._baseline + (1.0 - self.baseline_momentum) * batch_mean
                )
        else:
            advantages = returns

        if self.normalize_returns and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        return advantages

    def _evaluate_policy(
        self,
        collector: Collector,
        num_episodes: int,
        eval_seed_offset: int = 10_000,
    ) -> dict[str, float]:
        if num_episodes == 0:
            return {}

        self.policy.eval()
        ep_returns: list[float] = []
        ep_lengths: list[int] = []
        for i in range(num_episodes):
            ep = collector.collect_one_episode(episode_idx=eval_seed_offset + i)
            ep_returns.append(float(ep.reward.sum().item()))
            ep_lengths.append(len(ep))

        return {
            "val/mean_return": sum(ep_returns) / len(ep_returns),
            "val/mean_ep_len": sum(ep_lengths) / len(ep_lengths),
        }

    def fit(
        self,
        fabric: Fabric,
        datamodule: TrajectoryDataModule,
        max_epochs: int = 1,
        limit_train_batches: int | None = None,
        limit_val_batches: int | None = None,
        log_every_n_steps: int = 1,
        on_epoch_end: Callable[[int, dict[str, float], dict[str, Any]], bool] | None = None,
        on_step_end: Callable[[int], None] | None = None,
    ) -> dict[str, float]:
        """Run on-policy REINFORCE iterations (one fresh rollout + gradient update per epoch)."""
        collector = datamodule.collector
        buffer = datamodule.buffer
        validate_controller(self.controller, collector.env.action_spec)

        optimizer = self.configure_optimizers()
        model, optimizer = fabric.setup(self, optimizer)

        orig_controller = collector.controller
        orig_num_episodes = collector.num_episodes
        collector.controller = _RolloutController(self.controller, fabric.device)
        if limit_train_batches is not None:
            collector.num_episodes = min(orig_num_episodes, limit_train_batches)

        fabric.print(
            f"[REINFORCE] device={fabric.device} | max_epochs={max_epochs} | "
            f"episodes_per_epoch={collector.num_episodes} | gamma={self.gamma} | "
            f"baseline_momentum={self.baseline_momentum} | normalize_returns={self.normalize_returns}"
        )

        last_metrics: dict[str, float] = {}
        try:
            for epoch in range(max_epochs):
                buffer.reset()
                self.policy.train()
                collector.collect(buffer)

                episodes = list(buffer)
                if not episodes:
                    raise ValueError("Collector collected 0 episodes; ensure collector.num_episodes > 0.")
                ep_returns = [float(ep.reward.sum().item()) for ep in episodes]
                ep_lengths = [len(ep) for ep in episodes]

                obs_list = [datamodule.transform.transform_obs(ep.obs) for ep in episodes]
                obs_batch = torch.cat(obs_list, dim=0).to(fabric.device)
                actions = torch.cat([ep.action for ep in episodes], dim=0).to(fabric.device)
                returns = torch.cat(
                    [compute_returns(ep.reward, ep.done, self.gamma) for ep in episodes],
                    dim=0,
                ).to(fabric.device)

                advantages = self._compute_advantages(returns)

                optimizer.zero_grad()
                log_prob, entropy = model(obs_batch, actions)
                policy_loss = -(log_prob * advantages).mean()
                entropy_mean = entropy.mean()
                loss = policy_loss - self.ent_coef * entropy_mean
                fabric.backward(loss)
                if self.max_grad_norm is not None:
                    fabric.clip_gradients(model, optimizer, max_norm=self.max_grad_norm)
                optimizer.step()

                buffer.reset()

                global_step = epoch + 1
                train_metrics: dict[str, float] = {
                    "train/loss": float(loss.item()),
                    "train/policy_loss": float(policy_loss.item()),
                    "train/entropy": float(entropy_mean.item()),
                    "train/mean_return": sum(ep_returns) / len(ep_returns),
                    "train/mean_ep_len": sum(ep_lengths) / len(ep_lengths),
                }
                if self._baseline is not None:
                    train_metrics["train/baseline"] = self._baseline

                n_eval = self.eval_episodes if limit_val_batches is None else min(self.eval_episodes, limit_val_batches)
                val_metrics = self._evaluate_policy(collector, n_eval)

                epoch_metrics = {**train_metrics, **val_metrics}
                last_metrics = epoch_metrics

                if log_every_n_steps > 0 and global_step % log_every_n_steps == 0:
                    fabric.log_dict(epoch_metrics, step=global_step)
                if on_step_end is not None:
                    on_step_end(global_step)

                summary = " | ".join(f"{k}={v:.4f}" for k, v in epoch_metrics.items())
                fabric.print(f"[REINFORCE] epoch {global_step}/{max_epochs} | {summary}")

                if on_epoch_end is not None:
                    state = {
                        "model": model,
                        "optimizer": optimizer,
                        "epoch": epoch,
                        "global_step": global_step,
                    }
                    if on_epoch_end(epoch, epoch_metrics, state):
                        break
        finally:
            collector.controller = orig_controller
            collector.num_episodes = orig_num_episodes

        return last_metrics
