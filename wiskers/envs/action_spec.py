"""
PyTorch-native action space specifications independent of any environment backend.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, Self, runtime_checkable

import torch


@runtime_checkable
class ActionSpec(Protocol):
    """Protocol defining the PyTorch action contract for environments, policies, and planners."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> torch.dtype: ...

    @property
    def action_dim(self) -> int: ...

    def sample(self) -> torch.Tensor:
        """Sample a valid random action tensor conforming to this specification."""
        ...


@dataclass(frozen=True)
class DiscreteActionSpec:
    """Single categorical discrete action in ``{0, ..., n - 1}`` with shape ``(1,)`` and dtype ``int64``."""

    n: int

    def __post_init__(self) -> None:
        if self.n <= 0:
            raise ValueError(f"n must be positive, got {self.n}.")

    @property
    def shape(self) -> tuple[int, ...]:
        return (1,)

    @property
    def dtype(self) -> torch.dtype:
        return torch.int64

    @property
    def action_dim(self) -> int:
        return 1

    def sample(self) -> torch.Tensor:
        return torch.randint(0, self.n, self.shape, dtype=self.dtype)


@dataclass(frozen=True, eq=False)
class BoundedActionSpec:
    """Finite bounded 1D floating-point action tensor specification."""

    low: torch.Tensor
    high: torch.Tensor

    def __post_init__(self) -> None:
        if self.low.ndim != 1 or self.low.shape[0] <= 0:
            raise ValueError(f"Bounds must be non-empty 1D tensors, got shape {tuple(self.low.shape)}.")
        if self.low.shape != self.high.shape:
            raise ValueError(f"Bounds shapes {tuple(self.low.shape)}, {tuple(self.high.shape)} must match.")
        if self.low.dtype != self.high.dtype:
            raise ValueError(f"Bounds dtypes {self.low.dtype}, {self.high.dtype} must match.")
        if self.low.device != self.high.device:
            raise ValueError(f"Bounds devices {self.low.device}, {self.high.device} must match.")
        if not self.low.dtype.is_floating_point:
            raise ValueError(f"BoundedActionSpec requires a floating-point dtype, got {self.low.dtype}.")
        if not (torch.isfinite(self.low).all() and torch.isfinite(self.high).all()):
            raise ValueError("Bounds must be finite (no NaN or inf).")
        if torch.any(self.low > self.high):
            raise ValueError("Each element of low must be <= high.")

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.low.shape)

    @property
    def dtype(self) -> torch.dtype:
        return self.low.dtype

    @property
    def action_dim(self) -> int:
        return self.low.shape[0]

    def __eq__(self, other: object) -> bool:
        """
        Custom equality because default dataclass ``__eq__`` uses tensor ``==``, which returns a
        boolean tensor and raises on multi-element tensors, mismatched shapes, or mismatched devices.
        Checking devices first and comparing with ``torch.equal`` validates shape, dtype, and values.
        """
        if not isinstance(other, BoundedActionSpec):
            return NotImplemented
        if self.low.device != other.low.device:
            return False
        return torch.equal(self.low, other.low) and torch.equal(self.high, other.high)

    @classmethod
    def from_range(
        cls,
        low: float,
        high: float,
        dim: int = 1,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> Self:
        """Build a spec with uniform ``[low, high]`` bounds across ``dim`` dimensions."""
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        return cls(
            low=torch.full((dim,), low, dtype=dtype, device=device),
            high=torch.full((dim,), high, dtype=dtype, device=device),
        )

    @classmethod
    def from_bounds(
        cls,
        low: Sequence[float],
        high: Sequence[float],
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> Self:
        """Build a spec from per-dimension ``low`` and ``high`` bound sequences."""
        return cls(
            low=torch.tensor(low, dtype=dtype, device=device),
            high=torch.tensor(high, dtype=dtype, device=device),
        )

    def sample(self) -> torch.Tensor:
        return self.low + torch.rand(self.shape, dtype=self.dtype, device=self.low.device) * (self.high - self.low)
