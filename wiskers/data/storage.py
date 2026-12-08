"""
Pluggable storage backends for episode buffers.
"""

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Iterator, Sequence
from typing import overload

from wiskers.data.episode import Episode


class Storage(Sequence[Episode], ABC):
    """Abstract base class for episode storage backends."""

    @property
    @abstractmethod
    def max_size(self) -> int | None:
        """Maximum episode capacity, or ``None`` if unbounded."""
        ...

    @abstractmethod
    def add(self, episode: Episode) -> None:
        """Append ``episode`` to the storage backend."""
        ...

    @abstractmethod
    def clear(self) -> None:
        """Remove all stored episodes."""
        ...

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __iter__(self) -> Iterator[Episode]: ...

    # Typing overloads so static checkers narrow types: storage[0] -> Episode, storage[:5] -> list[Episode]
    @overload
    def __getitem__(self, idx: int) -> Episode: ...

    @overload
    def __getitem__(self, idx: slice) -> list[Episode]: ...

    @abstractmethod
    def __getitem__(self, idx: int | slice) -> Episode | list[Episode]: ...


class ListStorage(Storage):
    """
    In-memory episode storage backed by a ``list`` or bounded ``deque``.

    Args:
        max_size (int | None): Maximum number of episodes to retain with FIFO
            eviction, or ``None`` for unbounded storage. Defaults to ``None``.
    """

    def __init__(self, max_size: int | None = None) -> None:
        if max_size is not None and max_size < 1:
            raise ValueError(f"max_size must be >= 1 or None, got {max_size}.")
        self._max_size = max_size
        self._episodes: list[Episode] | deque[Episode] = deque(maxlen=max_size) if max_size is not None else []

    @property
    def max_size(self) -> int | None:
        return self._max_size

    def add(self, episode: Episode) -> None:
        self._episodes.append(episode)

    def clear(self) -> None:
        self._episodes.clear()

    def __len__(self) -> int:
        return len(self._episodes)

    def __iter__(self) -> Iterator[Episode]:
        return iter(self._episodes)

    # Typing overloads so static checkers narrow types: storage[0] -> Episode, storage[:5] -> list[Episode]
    @overload
    def __getitem__(self, idx: int) -> Episode: ...

    @overload
    def __getitem__(self, idx: slice) -> list[Episode]: ...

    def __getitem__(self, idx: int | slice) -> Episode | list[Episode]:
        if isinstance(idx, slice):
            if isinstance(self._episodes, list):
                return self._episodes[idx]
            return list(self._episodes)[idx]
        return self._episodes[idx]

    def __repr__(self) -> str:
        if self._max_size is not None:
            return f"ListStorage(episodes={len(self._episodes)}/{self._max_size})"
        return f"ListStorage(episodes={len(self._episodes)})"
