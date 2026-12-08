"""
Buffers for trajectory rollouts and replay.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from typing import overload

import torch

from wiskers.data.episode import Episode
from wiskers.data.sampler import TrajectorySampler
from wiskers.data.storage import Storage


class Buffer(ABC):
    """
    Abstract base class for episode buffers.

    Delegates episode persistence to a pluggable :class:`Storage` backend while
    handling device placement, sampling, indexing, and trajectory metrics.

    Args:
        storage (Storage): Underlying episode storage backend.
        sampler (TrajectorySampler | None): Optional sampling strategy used by
            :meth:`sample`. Defaults to ``None``.
        device (torch.device | str): Device on which stored episodes are kept. Defaults to ``"cpu"``.
    """

    def __init__(
        self,
        storage: Storage,
        sampler: TrajectorySampler | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.storage = storage
        self.sampler = sampler
        self.device = torch.device(device)

    def add(self, episode: Episode) -> None:
        """Store a non-empty episode on ``self.device`` and reset sampler iteration state."""
        if len(episode) > 0:
            self.storage.add(episode.to(self.device))
            if self.sampler is not None:
                self.sampler.reset()

    def sample(self, batch_size: int = 1) -> list[Episode]:
        """Sample ``batch_size`` episode chunks using ``self.sampler``."""
        if self.sampler is None:
            raise RuntimeError(f"{type(self).__name__} has no sampler configured.")
        if self.is_empty:
            raise RuntimeError(f"Cannot sample from an empty {type(self).__name__}.")
        return self.sampler.sample(self.storage, batch_size=batch_size)

    @abstractmethod
    def __repr__(self) -> str: ...

    def reset(self) -> None:
        """Clear all stored episodes in the buffer and reset sampler iteration state."""
        self.storage.clear()
        if self.sampler is not None:
            self.sampler.reset()

    @property
    def is_empty(self) -> bool:
        """Return True if the buffer contains no episodes."""
        return len(self.storage) == 0

    @property
    def num_episodes(self) -> int:
        """Number of episodes currently stored."""
        return len(self.storage)

    @property
    def num_steps(self) -> int:
        """Total number of environment steps stored across all episodes."""
        return sum(len(ep) for ep in self.storage)

    @property
    def episodes(self) -> Sequence[Episode]:
        """Sequence view of all currently stored episodes."""
        return self.storage

    def __len__(self) -> int:
        return len(self.storage)

    def __iter__(self) -> Iterator[Episode]:
        return iter(self.storage)

    @overload
    def __getitem__(self, idx: int) -> Episode: ...

    @overload
    def __getitem__(self, idx: slice) -> list[Episode]: ...

    def __getitem__(self, idx: int | slice) -> Episode | list[Episode]:
        return self.storage[idx]


class ReplayBuffer(Buffer):
    """
    Replay buffer of Episodes backed by a pluggable :class:`Storage` (e.g. bounded :class:`ListStorage`).

    Intended for off-policy algorithms (online: DQN, SAC, TD3, Dreamer; offline: CQL, IQL, BC).

    Args:
        storage (Storage): Storage backend managing episode retention and capacity.
        sampler (TrajectorySampler | None): Optional sampling strategy used by :meth:`sample`.
        device (torch.device | str): Device on which stored episodes are kept. Defaults to ``"cpu"``.
    """

    def __init__(
        self,
        storage: Storage,
        sampler: TrajectorySampler | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__(storage, sampler=sampler, device=device)

    def __repr__(self) -> str:
        if self.storage.max_size is not None:
            return f"ReplayBuffer(episodes={self.num_episodes}/{self.storage.max_size}, total_steps={self.num_steps})"
        return f"ReplayBuffer(episodes={self.num_episodes}, total_steps={self.num_steps})"


class RolloutBuffer(Buffer):
    """
    Transient buffer that stores episodes collected during an active rollout.

    Backed by a pluggable :class:`Storage` (typically an unbounded :class:`ListStorage`).
    Typically cleared via ``reset()`` after processing each rollout batch or epoch.

    Intended for on-policy algorithms (inherently online: PPO, A2C, TRPO, REINFORCE).

    Args:
        storage (Storage): Storage backend managing episode retention.
        sampler (TrajectorySampler | None): Optional sampling strategy used by :meth:`sample`.
        device (torch.device | str): Device on which stored episodes are kept. Defaults to ``"cpu"``.
    """

    def __init__(
        self,
        storage: Storage,
        sampler: TrajectorySampler | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__(storage, sampler=sampler, device=device)

    def __repr__(self) -> str:
        return f"RolloutBuffer(episodes={self.num_episodes}, total_steps={self.num_steps})"
