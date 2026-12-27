import pytest
import torch
from tensordict import TensorDict

from wiskers.algorithms.returns import (
    compute_gae,
    compute_lambda_returns,
    compute_returns,
    compute_td_targets,
)
from wiskers.data.episode import Episode


def test_compute_returns_hand_calculated_and_episode_reset():
    rewards = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    dones = torch.tensor([[False], [True], [False], [False]])
    gamma = 0.5

    returns = compute_returns(rewards, dones, gamma=gamma)
    expected = torch.tensor([[2.0], [2.0], [5.0], [4.0]])
    assert torch.allclose(returns, expected)

    # gamma=0 returns immediate rewards
    assert torch.allclose(compute_returns(rewards, dones, gamma=0.0), rewards)


def test_compute_returns_batched_empty_and_episode_integration():
    rewards = torch.tensor([[[1.0], [1.0]], [[2.0], [2.0]]])
    dones = torch.zeros_like(rewards, dtype=torch.bool)
    returns = compute_returns(rewards, dones, gamma=0.5)
    assert returns.shape == (2, 2, 1)
    assert torch.allclose(returns, torch.tensor([[[1.5], [1.0]], [[3.0], [2.0]]]))

    empty = compute_returns(torch.empty(0, 1), torch.empty(0, 1, dtype=torch.bool))
    assert empty.shape == (0, 1)

    ep = Episode(
        obs=TensorDict({"state": torch.zeros(4, 2)}, batch_size=[4]),
        action=torch.zeros(3, 1),
        reward=torch.tensor([[1.0], [1.0], [1.0]]),
        terminated=torch.tensor([[False], [False], [True]]),
        truncated=torch.tensor([[False], [False], [False]]),
    )
    ep_returns = compute_returns(ep.reward, ep.done, gamma=0.5)
    assert torch.allclose(ep_returns, torch.tensor([[1.75], [1.5], [1.0]]))


def test_compute_td_targets():
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    next_values = torch.tensor([[10.0], [20.0], [30.0]])
    terminated = torch.tensor([[False], [True], [False]])

    targets = compute_td_targets(rewards, next_values, terminated, gamma=0.5)
    assert torch.allclose(targets, torch.tensor([[6.0], [2.0], [18.0]]))
    assert torch.allclose(compute_td_targets(rewards, next_values, terminated, gamma=0.0), rewards)


def test_compute_gae_lambda_extremes_and_truncation():
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    values = torch.tensor([[0.5], [1.0], [1.5]])
    next_values = torch.tensor([[1.0], [1.5], [2.0]])
    terminated = torch.tensor([[False], [False], [True]])
    truncated = torch.tensor([[False], [False], [False]])
    gamma = 0.5

    # gae_lambda=0 -> 1-step TD error and TD targets
    adv_0, ret_0 = compute_gae(rewards, values, next_values, terminated, truncated, gamma=gamma, gae_lambda=0.0)
    td_targets = compute_td_targets(rewards, next_values, terminated, gamma=gamma)
    assert torch.allclose(ret_0, td_targets)
    assert torch.allclose(adv_0, td_targets - values)

    # gae_lambda=1 on terminated episode -> exact Monte Carlo returns
    adv_1, ret_1 = compute_gae(rewards, values, next_values, terminated, truncated, gamma=gamma, gae_lambda=1.0)
    mc = compute_returns(rewards, terminated | truncated, gamma=gamma)
    assert torch.allclose(ret_1, mc)
    assert torch.allclose(adv_1, mc - values)

    # Truncated step still bootstraps next_values[1] but cuts the trace from step 2
    trunc_flags = torch.tensor([[False], [True], [False]])
    term_flags = torch.tensor([[False], [False], [True]])
    adv_t, ret_t = compute_gae(rewards, values, next_values, term_flags, trunc_flags, gamma=gamma, gae_lambda=1.0)
    delta_1 = rewards[1] + gamma * next_values[1] - values[1]
    assert torch.allclose(adv_t[1], delta_1)
    assert torch.allclose(ret_t[1], rewards[1] + gamma * next_values[1])
    assert torch.allclose(adv_t[2], rewards[2] - values[2])

    # Empty sequence
    empty_adv, empty_ret = compute_gae(
        torch.empty(0, 1),
        torch.empty(0, 1),
        torch.empty(0, 1),
        torch.empty(0, 1, dtype=torch.bool),
        torch.empty(0, 1, dtype=torch.bool),
    )
    assert empty_adv.shape == (0, 1) and empty_ret.shape == (0, 1)


def test_compute_gae_batched():
    rewards = torch.ones(2, 3, 1)
    values = torch.zeros(2, 3, 1)
    next_values = torch.zeros(2, 3, 1)
    terminated = torch.tensor([[[False], [False], [True]], [[False], [False], [True]]])
    truncated = torch.zeros_like(terminated)

    adv, ret = compute_gae(rewards, values, next_values, terminated, truncated, gamma=0.5, gae_lambda=1.0)
    expected = torch.tensor([[[1.75], [1.5], [1.0]], [[1.75], [1.5], [1.0]]])
    assert torch.allclose(adv, expected)
    assert torch.allclose(ret, expected)


def test_compute_lambda_returns():
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    values = torch.tensor([[0.5], [1.0], [1.5]])
    next_values = torch.tensor([[1.0], [1.5], [2.0]])
    terminated = torch.tensor([[False], [False], [True]])
    truncated = torch.zeros_like(terminated)
    gamma = 0.5

    # lam=0 -> 1-step TD target
    assert torch.allclose(
        compute_lambda_returns(rewards, next_values, terminated, gamma=gamma, lam=0.0),
        compute_td_targets(rewards, next_values, terminated, gamma=gamma),
    )

    # lam=1 on terminated episode -> Monte Carlo returns
    assert torch.allclose(
        compute_lambda_returns(rewards, next_values, terminated, gamma=gamma, lam=1.0),
        compute_returns(rewards, terminated, gamma=gamma),
    )

    # Matches GAE value targets when truncated is all False
    _, gae_returns = compute_gae(rewards, values, next_values, terminated, truncated, gamma=gamma, gae_lambda=0.8)
    lam_returns = compute_lambda_returns(rewards, next_values, terminated, gamma=gamma, lam=0.8)
    assert torch.allclose(lam_returns, gae_returns)

    # Soft float termination probabilities work (e.g., Dreamer continue head)
    soft_term = torch.tensor([[0.0], [0.5], [1.0]])
    soft_returns = compute_lambda_returns(rewards, next_values, soft_term, gamma=gamma, lam=0.95)
    assert soft_returns.shape == (3, 1)
    assert torch.allclose(soft_returns[-1], rewards[-1])

    empty = compute_lambda_returns(torch.empty(0, 1), torch.empty(0, 1), torch.empty(0, 1, dtype=torch.bool))
    assert empty.shape == (0, 1)


def test_returns_validation():
    r = torch.ones(3, 1)
    d = torch.zeros(3, 1, dtype=torch.bool)

    with pytest.raises(ValueError, match="gamma must be in"):
        compute_returns(r, d, gamma=1.1)
    with pytest.raises(ValueError, match="gae_lambda must be in"):
        compute_gae(r, r, r, d, d, gae_lambda=-0.1)
    with pytest.raises(ValueError, match="lam must be in"):
        compute_lambda_returns(r, r, d, lam=1.5)
    with pytest.raises(ValueError, match="shape"):
        compute_returns(r, torch.zeros(2, 1, dtype=torch.bool))
    with pytest.raises(ValueError, match="shape"):
        compute_td_targets(r, torch.ones(2, 1), d)
    with pytest.raises(ValueError, match="shape"):
        compute_returns(torch.ones(3), torch.zeros(3, dtype=torch.bool))
    with pytest.raises(TypeError, match="floating-point"):
        compute_returns(torch.ones(3, 1, dtype=torch.long), d)
    with pytest.raises(TypeError, match="values must be a floating-point"):
        compute_gae(r, torch.zeros(3, 1, dtype=torch.long), r, d, d)
    with pytest.raises(TypeError, match="next_values must be a floating-point"):
        compute_td_targets(r, torch.zeros(3, 1, dtype=torch.long), d)
    with pytest.raises(TypeError, match="dones must be a boolean"):
        compute_returns(r, torch.zeros(3, 1, dtype=torch.float32))
    with pytest.raises(TypeError, match="terminated must be a boolean"):
        compute_td_targets(r, r, torch.zeros(3, 1, dtype=torch.float32))
    with pytest.raises(TypeError, match="terminated must be a boolean"):
        compute_gae(r, r, r, torch.zeros(3, 1, dtype=torch.float32), d)
    with pytest.raises(TypeError, match="truncated must be a boolean"):
        compute_gae(r, r, r, d, torch.zeros(3, 1, dtype=torch.long))
    with pytest.raises(TypeError, match="terminated must be a boolean or floating-point"):
        compute_lambda_returns(r, r, torch.zeros(3, 1, dtype=torch.long))
