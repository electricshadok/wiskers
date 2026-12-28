from dataclasses import FrozenInstanceError

import pytest
import torch

from wiskers.envs.action_spec import ActionSpec, BoundedActionSpec, DiscreteActionSpec


def test_discrete_action_spec():
    spec = DiscreteActionSpec(n=4)
    assert isinstance(spec, ActionSpec)
    assert spec.action_dim == 1
    assert spec.shape == (1,)
    assert spec.dtype == torch.int64

    sample = spec.sample()
    assert sample.shape == (1,)
    assert sample.dtype == torch.int64
    assert 0 <= int(sample.item()) < 4

    with pytest.raises(FrozenInstanceError):
        setattr(spec, "n", 2)
    with pytest.raises(ValueError):
        DiscreteActionSpec(n=0)


def test_bounded_action_spec_float():
    spec = BoundedActionSpec(
        low=torch.full((3,), -2.0),
        high=torch.full((3,), 1.0),
    )
    assert isinstance(spec, ActionSpec)
    assert spec.action_dim == 3
    assert spec.shape == (3,)
    assert spec.dtype == torch.float32
    assert spec == BoundedActionSpec(low=torch.full((3,), -2.0), high=torch.full((3,), 1.0))
    assert spec != BoundedActionSpec(low=torch.full((3,), -1.0), high=torch.full((3,), 1.0))

    sample = spec.sample()
    assert sample.shape == (3,)
    assert sample.dtype == torch.float32
    assert torch.all(sample >= spec.low) and torch.all(sample <= spec.high)

    with pytest.raises(FrozenInstanceError):
        setattr(spec, "low", torch.zeros(3))


def test_bounded_action_spec_from_range():
    spec = BoundedActionSpec.from_range(low=-2.0, high=1.0, dim=3)
    assert isinstance(spec, ActionSpec)
    assert spec == BoundedActionSpec(low=torch.full((3,), -2.0), high=torch.full((3,), 1.0))
    assert spec.shape == (3,)
    assert spec.dtype == torch.float32

    default_dim = BoundedActionSpec.from_range(low=-3.0, high=3.0)
    assert default_dim.shape == (1,)
    assert default_dim.action_dim == 1

    float64_spec = BoundedActionSpec.from_range(low=-1.0, high=1.0, dim=2, dtype=torch.float64)
    assert float64_spec.dtype == torch.float64

    with pytest.raises(ValueError, match="dim must be positive"):
        BoundedActionSpec.from_range(low=-1.0, high=1.0, dim=0)
    with pytest.raises(ValueError, match="dim must be positive"):
        BoundedActionSpec.from_range(low=-1.0, high=1.0, dim=-1)
    with pytest.raises(ValueError):
        BoundedActionSpec.from_range(low=2.0, high=1.0, dim=2)
    with pytest.raises(ValueError, match="floating-point"):
        BoundedActionSpec.from_range(low=-1.0, high=1.0, dim=2, dtype=torch.int64)
    with pytest.raises(ValueError, match="finite"):
        BoundedActionSpec.from_range(low=float("-inf"), high=1.0, dim=2)


def test_bounded_action_spec_from_bounds():
    spec = BoundedActionSpec.from_bounds(low=(-1.0, 0.0, 0.0), high=(1.0, 1.0, 1.0))
    assert isinstance(spec, ActionSpec)
    assert spec == BoundedActionSpec(
        low=torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float32),
        high=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
    )
    assert spec.shape == (3,)
    assert spec.dtype == torch.float32

    float64_spec = BoundedActionSpec.from_bounds(low=(-1.0, 0.0), high=(1.0, 2.0), dtype=torch.float64)
    assert float64_spec.dtype == torch.float64

    with pytest.raises(ValueError):
        BoundedActionSpec.from_bounds(low=(), high=())
    with pytest.raises(ValueError):
        BoundedActionSpec.from_bounds(low=(0.0, 0.0), high=(1.0,))
    with pytest.raises(ValueError):
        BoundedActionSpec.from_bounds(low=(2.0, 0.0), high=(1.0, 1.0))
    with pytest.raises(ValueError, match="floating-point"):
        BoundedActionSpec.from_bounds(low=(0.0, 0.0), high=(1.0, 1.0), dtype=torch.int64)


def test_bounded_action_spec_validation():
    with pytest.raises(ValueError):
        BoundedActionSpec(low=torch.tensor(0.0), high=torch.tensor(1.0))
    with pytest.raises(ValueError):
        BoundedActionSpec(low=torch.zeros(2, 3), high=torch.ones(2, 3))
    with pytest.raises(ValueError):
        BoundedActionSpec(low=torch.zeros(0), high=torch.ones(0))
    with pytest.raises(ValueError):
        BoundedActionSpec(low=torch.zeros(2), high=torch.ones(3))
    with pytest.raises(ValueError):
        BoundedActionSpec(low=torch.zeros(3, dtype=torch.float32), high=torch.ones(3, dtype=torch.float64))
    with pytest.raises(ValueError, match="floating-point"):
        BoundedActionSpec(low=torch.zeros(3, dtype=torch.int64), high=torch.ones(3, dtype=torch.int64))
    with pytest.raises(ValueError, match="floating-point"):
        BoundedActionSpec(low=torch.zeros(3, dtype=torch.bool), high=torch.ones(3, dtype=torch.bool))
    with pytest.raises(ValueError, match="devices"):
        BoundedActionSpec(low=torch.zeros(2), high=torch.ones(2, device="meta"))
    with pytest.raises(ValueError, match="finite"):
        BoundedActionSpec(low=torch.tensor([float("nan")]), high=torch.tensor([1.0]))
    with pytest.raises(ValueError, match="finite"):
        BoundedActionSpec(low=torch.tensor([float("-inf")]), high=torch.tensor([1.0]))
    with pytest.raises(ValueError, match="finite"):
        BoundedActionSpec(low=torch.tensor([0.0]), high=torch.tensor([float("inf")]))
    with pytest.raises(ValueError):
        BoundedActionSpec(low=torch.full((3,), 2.0), high=torch.full((3,), 1.0))


def test_bounded_action_spec_device():
    cpu_spec = BoundedActionSpec(
        low=torch.tensor([-1.0, 0.0, -0.5]),
        high=torch.tensor([1.0, 2.0, 0.5]),
    )
    assert cpu_spec.sample().device == cpu_spec.low.device

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else None)
    if device is not None:
        dev_spec = BoundedActionSpec(
            low=cpu_spec.low.to(device),
            high=cpu_spec.high.to(device),
        )
        assert cpu_spec != dev_spec
        sample = dev_spec.sample()
        assert sample.device == dev_spec.low.device
        assert sample.shape == dev_spec.shape
        assert sample.dtype == dev_spec.dtype
        assert torch.all(sample >= dev_spec.low) and torch.all(sample <= dev_spec.high)

        range_spec = BoundedActionSpec.from_range(-1.0, 1.0, dim=3, device=device)
        assert range_spec.low.device == dev_spec.low.device
        assert range_spec.high.device == dev_spec.high.device

        bounds_spec = BoundedActionSpec.from_bounds((-1.0, 0.0), (1.0, 2.0), device=device)
        assert bounds_spec.low.device == dev_spec.low.device
        assert bounds_spec.high.device == dev_spec.high.device
