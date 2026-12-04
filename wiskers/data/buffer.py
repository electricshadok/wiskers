"""
Buffers for trajectory rollouts and replay.
"""

from abc import ABC, abstractmethod
from collections import deque
from typing import Iterator, Sequence

import torch

from wiskers.data.episode import Episode
from wiskers.data.sampler import TrajectorySampler


class Buffer(ABC):
    """
    Abstract base class for episode buffers.

    Subclasses manage storage (e.g. deque with fixed capacity for ReplayBuffer,
    or a list for RolloutBuffer). Episode indexing, iteration, sampling, and
    metrics are provided by the base class.

    Args:
        episodes (list[Episode] | deque[Episode]): Underlying episode container.
        sampler (TrajectorySampler | None): Optional sampling strategy used by
            :meth:`sample`. Defaults to ``None``.
        device (torch.device | str): Device on which stored episodes are kept. Defaults to ``"cpu"``.
    """

    def __init__(
        self,
        episodes: list[Episode] | deque[Episode],
        sampler: TrajectorySampler | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self._episodes = episodes
        self.sampler = sampler
        self.device = torch.device(device)

    def add(self, episode: Episode) -> None:
        """Store a non-empty episode on self.device and reset sampler iteration state."""
        if len(episode) > 0:
            self._episodes.append(episode.to(self.device))
            if self.sampler is not None:
                self.sampler.reset()

    def sample(self, batch_size: int = 1) -> list[Episode]:
        """Sample ``batch_size`` episode chunks using ``self.sampler``."""
        if self.sampler is None:
            raise RuntimeError(f"{type(self).__name__} has no sampler configured.")
        if self.is_empty:
            raise RuntimeError(f"Cannot sample from an empty {type(self).__name__}.")
        return self.sampler.sample(self.episodes, batch_size=batch_size)

    @abstractmethod
    def __repr__(self) -> str: ...

    def reset(self) -> None:
        """Clear all stored episodes in the buffer and reset sampler iteration state."""
        self._episodes.clear()
        if self.sampler is not None:
            self.sampler.reset()

    @property
    def is_empty(self) -> bool:
        """Return True if the buffer contains no episodes."""
        return len(self._episodes) == 0

    @property
    def num_episodes(self) -> int:
        """Number of episodes currently stored."""
        return len(self._episodes)

    @property
    def num_steps(self) -> int:
        """Total number of environment steps stored across all episodes."""
        return sum(len(ep) for ep in self._episodes)

    @property
    def episodes(self) -> Sequence[Episode]:
        """Sequence view of all currently stored episodes."""
        return list(self._episodes)

    def __len__(self) -> int:
        return len(self._episodes)

    def __iter__(self) -> Iterator[Episode]:
        return iter(self._episodes)

    def __getitem__(self, idx: int | slice) -> Episode | list[Episode]:
        if isinstance(idx, slice):
            return list(self._episodes)[idx]
        return self._episodes[idx]


class ReplayBuffer(Buffer):
    """
    Fixed-capacity circular buffer of Episodes.

    Backed by a collections.deque(maxlen=capacity_episodes). Adding a new
    episode to a full buffer automatically evicts the oldest one (FIFO, O(1)).

    Intended for off-policy algorithms (online: DQN, SAC, TD3, Dreamer; offline: CQL, IQL, BC).

    Args:
        capacity_episodes (int): Max number of complete episodes to store before evicting.
        sampler (TrajectorySampler | None): Optional sampling strategy used by :meth:`sample`.
        device (torch.device | str): Device on which stored episodes are kept. Defaults to ``"cpu"``.
    """

    def __init__(
        self,
        capacity_episodes: int,
        sampler: TrajectorySampler | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__(deque(maxlen=capacity_episodes), sampler=sampler, device=device)
        self.capacity_episodes = capacity_episodes

    def __repr__(self) -> str:
        return f"ReplayBuffer(episodes={self.num_episodes}/{self.capacity_episodes}, total_steps={self.num_steps})"


class RolloutBuffer(Buffer):
    """
    Transient buffer that stores episodes collected during an active rollout.

    Stores episodes in a list. Typically cleared via reset() after processing
    each rollout batch or epoch.

    Intended for on-policy algorithms (inherently online: PPO, A2C, TRPO, REINFORCE).

    Args:
        sampler (TrajectorySampler | None): Optional sampling strategy used by :meth:`sample`.
        device (torch.device | str): Device on which stored episodes are kept. Defaults to ``"cpu"``.
    """

    def __init__(
        self,
        sampler: TrajectorySampler | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__([], sampler=sampler, device=device)

    def __repr__(self) -> str:
        return f"RolloutBuffer(episodes={self.num_episodes}, total_steps={self.num_steps})"
