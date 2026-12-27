"""
Discounted return, TD target, and advantage estimators shared across RL algorithms.

All sequence functions operate on tensors of shape ``(..., T, 1)``, supporting both
a single ``Episode`` trajectory ``(T, 1)`` and batched rollouts ``(B, T, 1)``.
"""

from typing import Literal

import torch


def _check_factor(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value}.")


def _check_tensors(
    rewards: torch.Tensor,
    *others: tuple[str, torch.Tensor, Literal["float", "bool", "prob"]],
    require_sequence: bool = True,
) -> None:
    """Validate shapes, devices, and dtypes via O(1) metadata checks (no host/device sync)."""
    if not rewards.is_floating_point():
        raise TypeError(f"rewards must be a floating-point tensor, got {rewards.dtype}.")
    if require_sequence and (rewards.ndim < 2 or rewards.shape[-1] != 1):
        raise ValueError(f"rewards must have shape (..., T, 1), got {tuple(rewards.shape)}.")
    for name, tensor, kind in others:
        if tensor.shape != rewards.shape:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} must match rewards shape {tuple(rewards.shape)}.")
        if tensor.device != rewards.device:
            raise ValueError(f"{name} device {tensor.device} must match rewards device {rewards.device}.")
        if kind == "float" and not tensor.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor, got {tensor.dtype}.")
        if kind == "bool" and tensor.dtype != torch.bool:
            raise TypeError(f"{name} must be a boolean tensor, got {tensor.dtype}.")
        if kind == "prob" and not (tensor.dtype == torch.bool or tensor.is_floating_point()):
            raise TypeError(f"{name} must be a boolean or floating-point tensor, got {tensor.dtype}.")


def compute_returns(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    """
    Compute Monte Carlo discounted returns ``G_t`` via backward recursion.

    Used by:
        - **REINFORCE** (policy gradient target ``G_t`` or ``G_t - b(s_t)``).
        - **Monte Carlo value estimation** (critic regression target ``V(s_t) -> G_t``).

    Formula:
        ``G_t = r_t + gamma * (1 - done_t) * G_{t+1}``

    Args:
        rewards: Floating-point reward tensor of shape ``(..., T, 1)``.
        dones: Episode-boundary boolean flags (``torch.bool``) of shape ``(..., T, 1)``.
        gamma: Discount factor in ``[0, 1]``. Defaults to ``0.99``.

    Returns:
        Discounted return tensor ``G`` of shape ``(..., T, 1)``.
    """
    _check_factor("gamma", gamma)
    _check_tensors(rewards, ("dones", dones, "bool"))

    T = rewards.shape[-2]
    returns = torch.empty_like(rewards)
    if T == 0:
        return returns

    not_done = 1.0 - dones.to(rewards.dtype)
    running = torch.zeros_like(rewards[..., 0, :])
    for t in reversed(range(T)):
        running = rewards[..., t, :] + gamma * not_done[..., t, :] * running
        returns[..., t, :] = running
    return returns


def compute_td_targets(
    rewards: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    """
    Compute 1-step bootstrapped TD targets.

    Used by:
        - **DQN / Double DQN / Dueling DQN** (with target Q-network values).
        - **DDPG / TD3 / SAC** (off-policy actor-critic Bellman backup targets).

    Formula:
        ``y_t = r_t + gamma * (1 - terminated_t) * V(s_{t+1})``

    Only ``terminated`` zeroes the bootstrap term; time-limit truncations continue
    bootstrapping from ``next_values``.

    Args:
        rewards: Floating-point reward tensor (e.g., ``(B, 1)``, ``(T, 1)``, or ``(B, T, 1)``).
        next_values: Floating-point value estimate at ``s_{t+1}``, matching ``rewards.shape``.
        terminated: True-terminal boolean flags (``torch.bool``), matching ``rewards.shape``.
        gamma: Discount factor in ``[0, 1]``. Defaults to ``0.99``.

    Returns:
        TD target tensor with the same shape and dtype as ``rewards``.
    """
    _check_factor("gamma", gamma)
    _check_tensors(
        rewards,
        ("next_values", next_values, "float"),
        ("terminated", terminated, "bool"),
        require_sequence=False,
    )

    not_terminated = 1.0 - terminated.to(rewards.dtype)
    return rewards + gamma * not_terminated * next_values


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute Generalized Advantage Estimation (GAE) advantages and value targets.

    Used by:
        - **PPO**, **A2C**, **A3C**, and **TRPO** (on-policy actor-critic).

    Formulas:
        ``delta_t = r_t + gamma * (1 - terminated_t) * V(s_{t+1}) - V(s_t)``
        ``A_t     = delta_t + gamma * gae_lambda * (1 - done_t) * A_{t+1}``
        ``R_t     = A_t + V(s_t)``

    where ``done_t = terminated_t | truncated_t``. True terminations zero the TD
    bootstrap, while truncations still bootstrap from ``V(s_{t+1})`` and only cut
    the advantage trace across episode boundaries.

    Args:
        rewards: Floating-point reward tensor of shape ``(..., T, 1)``.
        values: Value estimates ``V(s_t)`` of shape ``(..., T, 1)``.
        next_values: Value estimates ``V(s_{t+1})`` of shape ``(..., T, 1)``.
        terminated: True-terminal boolean flags of shape ``(..., T, 1)``.
        truncated: Time-limit truncation boolean flags of shape ``(..., T, 1)``.
        gamma: Discount factor in ``[0, 1]``. Defaults to ``0.99``.
        gae_lambda: Bias-variance tradeoff parameter ``lambda`` in ``[0, 1]``
            (``0`` = 1-step TD error, ``1`` = Monte Carlo). Defaults to ``0.95``.

    Returns:
        Tuple ``(advantages, returns)``, each of shape ``(..., T, 1)``.
    """
    _check_factor("gamma", gamma)
    _check_factor("gae_lambda", gae_lambda)
    _check_tensors(
        rewards,
        ("values", values, "float"),
        ("next_values", next_values, "float"),
        ("terminated", terminated, "bool"),
        ("truncated", truncated, "bool"),
    )

    T = rewards.shape[-2]
    advantages = torch.empty_like(rewards)
    if T == 0:
        return advantages, torch.empty_like(rewards)

    not_terminated = 1.0 - terminated.to(rewards.dtype)
    not_done = 1.0 - (terminated | truncated).to(rewards.dtype)
    deltas = rewards + gamma * not_terminated * next_values - values

    running = torch.zeros_like(rewards[..., 0, :])
    for t in reversed(range(T)):
        running = deltas[..., t, :] + gamma * gae_lambda * not_done[..., t, :] * running
        advantages[..., t, :] = running

    returns = advantages + values
    return advantages, returns


def compute_lambda_returns(
    rewards: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> torch.Tensor:
    """
    Compute bootstrapped ``lambda``-returns for multi-step rollouts.

    Used by:
        - **Dreamer / DreamerV2 / DreamerV3** (latent imagination actor-critic targets).
        - **TD(lambda)** value learning.

    Formula (with ``G_T = V(s_T)``):
        ``G_t^lam = r_t + gamma * (1 - terminated_t) * ((1 - lam) * V(s_{t+1}) + lam * G_{t+1}^lam)``

    Accepts both ``torch.bool`` terminal flags and floating-point termination probabilities
    (assumed to lie in ``[0, 1]`` — not range-checked at runtime to avoid host/device syncs).

    Args:
        rewards: Floating-point reward tensor of shape ``(..., T, 1)``.
        next_values: Floating-point value estimates ``V(s_{t+1})`` of shape ``(..., T, 1)``.
        terminated: Terminal flags (``torch.bool``) or probabilities in ``[0, 1]`` of shape ``(..., T, 1)``.
        gamma: Discount factor in ``[0, 1]``. Defaults to ``0.99``.
        lam: Bootstrapping factor ``lambda`` in ``[0, 1]`` (``0`` = 1-step TD target,
            ``1`` = n-step Monte Carlo return with final bootstrap). Defaults to ``0.95``.

    Returns:
        Lambda-return tensor of shape ``(..., T, 1)``.
    """
    _check_factor("gamma", gamma)
    _check_factor("lam", lam)
    _check_tensors(rewards, ("next_values", next_values, "float"), ("terminated", terminated, "prob"))

    T = rewards.shape[-2]
    returns = torch.empty_like(rewards)
    if T == 0:
        return returns

    not_terminated = 1.0 - terminated.to(rewards.dtype)
    running = next_values[..., -1, :]
    for t in reversed(range(T)):
        bootstrap = (1.0 - lam) * next_values[..., t, :] + lam * running
        running = rewards[..., t, :] + gamma * not_terminated[..., t, :] * bootstrap
        returns[..., t, :] = running
    return returns
