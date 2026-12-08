"""
Samplers for drawing trajectory chunks from a sequence of episodes.

Designed to be instantiated inside a Buffer in Hydra configs via `_target_`:

    # in configs/dataset/breakout.yaml
    buffer:
      _target_: wiskers.data.buffer.ReplayBuffer
      storage:
        _target_: wiskers.data.storage.ListStorage
        max_size: 1000
      sampler:
        _target_: wiskers.data.sampler.UniformChunkSampler
        num_steps: 50
"""

import math
import random
from abc import ABC, abstractmethod
from collections.abc import Sequence

from wiskers.data.episode import Episode


class TrajectorySampler(ABC):
    """
    Abstract base class for trajectory samplers attached to a ``Buffer``
    (``ReplayBuffer`` or ``RolloutBuffer``).
    """

    def __init__(self, num_steps: int = 50, seed: int | None = None) -> None:
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        self.num_steps = num_steps
        self.seed = seed
        self._rng: random.Random | None = random.Random(seed) if seed is not None else None

    def reset(self) -> None:
        """Reset any internal iteration state (no-op for stateless samplers)."""

    @abstractmethod
    def sample(self, episodes: Sequence[Episode], batch_size: int) -> list[Episode]:
        """
        Sample up to ``batch_size`` episode chunks from ``episodes``.

        Args:
            episodes: Sequence of Episode objects to sample from.
            batch_size: Number of chunks to sample.

        Returns:
            List of Episode chunks of ``num_steps`` transitions (with ``num_steps + 1`` observations).
        """
        ...

    def __call__(self, episodes: Sequence[Episode], batch_size: int) -> list[Episode]:
        return self.sample(episodes, batch_size)


class WeightedChunkSampler(TrajectorySampler, ABC):
    """
    Base class for stateless, with-replacement chunk samplers using per-episode weights.

    Subclasses define how valid episodes are weighted via ``_episode_weights``.
    """

    @abstractmethod
    def _episode_weights(
        self,
        valid_episodes: list[tuple[int, Episode]],
        total_episodes: int,
    ) -> list[float]:
        """Compute unnormalized sampling weights for each valid ``(buffer_idx, episode)``."""
        ...

    def sample(self, episodes: Sequence[Episode], batch_size: int) -> list[Episode]:
        """Sample ``batch_size`` episode chunks from ``episodes`` with replacement."""
        if not episodes:
            raise RuntimeError("Cannot sample from an empty episode sequence.")

        valid = [(i, ep) for i, ep in enumerate(episodes) if len(ep) >= self.num_steps]
        if not valid:
            raise RuntimeError(
                f"Cannot sample chunks of length {self.num_steps}: "
                f"no episodes in buffer have length >= {self.num_steps}."
            )

        rng = self._rng if self._rng is not None else random
        weights = self._episode_weights(valid, total_episodes=len(episodes))
        chosen = rng.choices([ep for _, ep in valid], weights=weights, k=batch_size)
        chunks: list[Episode] = []
        for episode in chosen:
            start = rng.randint(0, len(episode) - self.num_steps)
            chunks.append(episode.slice(start, start + self.num_steps))
        return chunks


class UniformChunkSampler(WeightedChunkSampler):
    """
    Uniform transition-level chunk sampler.

    Typically used with ``ReplayBuffer`` (off-policy RL and world-model sequence
    training; samples with replacement).

    Samples contiguous chunks of fixed length `num_steps`. Episodes are chosen
    with probability proportional to their number of valid start positions:

        weight(ep) = len(ep) - num_steps + 1

    And the start index within the chosen episode is drawn uniformly at random:

        start ~ Uniform(0, len(ep) - num_steps)

    This two-level scheme guarantees that every valid (episode, start) pair
    in the buffer has equal probability — no transition is under-sampled
    relative to others regardless of episode length differences.

    Args:
        num_steps (int): Number of consecutive steps per sampled sequence.
        seed (int | None): Optional RNG seed for an isolated random stream.
                           If ``None``, uses Python's global ``random`` module.
    """

    def _episode_weights(
        self,
        valid_episodes: list[tuple[int, Episode]],
        total_episodes: int,
    ) -> list[float]:
        return [float(len(ep) - self.num_steps + 1) for _, ep in valid_episodes]

    def __repr__(self) -> str:
        return f"UniformChunkSampler(num_steps={self.num_steps})"


class RecencyWeightedSampler(WeightedChunkSampler):
    """
    Recency-biased chunk sampler.

    Typically used with ``ReplayBuffer`` (online off-policy / model-based RL,
    prioritizing recently collected episodes over older ones).

    Prioritizes recently added episodes over older ones, which is useful
    in online Model-Based RL to focus training on rollouts generated by
    the latest policy.

    The weight of each episode is:

        weight(ep_i) = (len(ep_i) - num_steps + 1) * exp(recency_factor * (i / N))

    where `i` is the index from oldest (0) to newest (N - 1) in the buffer.

    Args:
        num_steps (int): Number of consecutive steps per sampled sequence.
        recency_factor (float): Strength of the recency bias. 0.0 gives uniform
                                transition weighting; higher values heavily favor
                                recent episodes.
        seed (int | None): Optional RNG seed for an isolated random stream.
                           If ``None``, uses Python's global ``random`` module.
    """

    def __init__(self, num_steps: int = 50, recency_factor: float = 1.0, seed: int | None = None) -> None:
        super().__init__(num_steps=num_steps, seed=seed)
        self.recency_factor = recency_factor

    def _episode_weights(
        self,
        valid_episodes: list[tuple[int, Episode]],
        total_episodes: int,
    ) -> list[float]:
        denom = max(1, total_episodes - 1)
        return [
            (len(ep) - self.num_steps + 1) * math.exp(self.recency_factor * (i / denom)) for i, ep in valid_episodes
        ]

    def __repr__(self) -> str:
        return f"RecencyWeightedSampler(num_steps={self.num_steps}, recency_factor={self.recency_factor})"


class SamplerWithoutReplacement(TrajectorySampler):
    """
    Finite chunk sampler that iterates over buffer chunks without replacement.

    Intended for on-policy RL (``RolloutBuffer`` + REINFORCE / PPO), where each
    pass visits every chunk once (optionally shuffled) and raises ``StopIteration``
    once exhausted so ``TrajectoryDataset`` ends the epoch cleanly.

    Args:
        num_steps (int): Number of consecutive transitions per chunk (default: ``1``).
        stride (int | None): Step offset between adjacent chunk start indices within
            an episode. Defaults to ``num_steps`` (non-overlapping chunks).
        shuffle (bool): Whether to shuffle chunk order at the start of each pass.
        drop_last (bool): If ``True``, raise ``StopIteration`` instead of returning a
            trailing partial batch when fewer than ``batch_size`` chunks remain.
        seed (int | None): Optional RNG seed for an isolated shuffle stream.
            If ``None``, uses Python's global ``random`` module.
    """

    def __init__(
        self,
        num_steps: int = 1,
        stride: int | None = None,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__(num_steps=num_steps, seed=seed)
        resolved_stride = num_steps if stride is None else stride
        if resolved_stride < 1:
            raise ValueError(f"stride must be >= 1, got {resolved_stride}")
        self.stride = resolved_stride
        self.shuffle = shuffle
        self.drop_last = drop_last
        self._indices: list[tuple[int, int]] | None = None
        self._cursor: int = 0

    def reset(self) -> None:
        """Reset iteration cursor and cached chunk order for a fresh pass."""
        self._indices = None
        self._cursor = 0

    def _prepare_indices(self, episodes: Sequence[Episode]) -> list[tuple[int, int]]:
        """Build (and optionally shuffle) all valid ``(ep_idx, start)`` chunk windows for a pass."""
        # Skip episodes shorter than num_steps, and step by stride so every
        # [start, start + num_steps) window stays within bounds.
        indices = [
            (ep_idx, start)
            for ep_idx, ep in enumerate(episodes)
            if len(ep) >= self.num_steps
            for start in range(0, len(ep) - self.num_steps + 1, self.stride)
        ]
        if not indices:
            raise RuntimeError(
                f"Cannot sample chunks of length {self.num_steps}: "
                f"no episodes in buffer have length >= {self.num_steps}."
            )
        if self.shuffle:
            rng = self._rng if self._rng is not None else random
            rng.shuffle(indices)
        return indices

    def sample(self, episodes: Sequence[Episode], batch_size: int) -> list[Episode]:
        """Draw the next ``batch_size`` chunks without replacement, or raise ``StopIteration``."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not episodes:
            raise RuntimeError("Cannot sample from an empty episode sequence.")

        if self._indices is None:
            self._indices = self._prepare_indices(episodes)
            self._cursor = 0

        # End the pass once all chunks are consumed (or skip trailing partial batch if drop_last=True).
        remaining = len(self._indices) - self._cursor
        if remaining == 0 or (self.drop_last and remaining < batch_size):
            raise StopIteration

        # Take the next batch of windows, advance the cursor, and slice Episode chunks.
        end = min(self._cursor + batch_size, len(self._indices))
        batch_indices = self._indices[self._cursor : end]
        self._cursor = end
        return [episodes[ep_idx].slice(start, start + self.num_steps) for ep_idx, start in batch_indices]

    def __repr__(self) -> str:
        return (
            f"SamplerWithoutReplacement(num_steps={self.num_steps}, stride={self.stride}, "
            f"shuffle={self.shuffle}, drop_last={self.drop_last})"
        )
