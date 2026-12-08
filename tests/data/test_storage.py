import pytest
import torch
from hydra.utils import instantiate
from tensordict import TensorDict

from wiskers.data.buffer import ReplayBuffer, RolloutBuffer
from wiskers.data.episode import Episode
from wiskers.data.storage import ListStorage, Storage


def _make_episode(T: int = 6, action_dim: int = 2) -> Episode:
    return Episode(
        obs=TensorDict({"render": torch.randint(0, 256, (T + 1, 4, 4, 3), dtype=torch.uint8)}, batch_size=[T + 1]),
        action=torch.randn(T, action_dim, dtype=torch.float32),
        reward=torch.ones(T, 1, dtype=torch.float32),
        terminated=torch.zeros(T, 1, dtype=torch.bool),
        truncated=torch.zeros(T, 1, dtype=torch.bool),
    )


def test_storage_abc_cannot_be_instantiated():
    with pytest.raises(TypeError):
        Storage()  # type: ignore[abstract]


def test_list_storage_unbounded():
    storage = ListStorage()
    assert isinstance(storage, Storage)
    assert storage.max_size is None
    assert len(storage) == 0
    assert repr(storage) == "ListStorage(episodes=0)"

    ep1 = _make_episode(T=4)
    ep2 = _make_episode(T=5)
    storage.add(ep1)
    storage.add(ep2)

    assert len(storage) == 2
    assert storage[0] is ep1
    assert storage[1] is ep2
    assert storage[:1] == [ep1]
    assert list(storage) == [ep1, ep2]
    assert repr(storage) == "ListStorage(episodes=2)"

    storage.clear()
    assert len(storage) == 0


def test_list_storage_bounded_eviction():
    with pytest.raises(ValueError, match="max_size must be >= 1"):
        ListStorage(max_size=0)

    storage = ListStorage(max_size=2)
    assert storage.max_size == 2

    ep1 = _make_episode(T=4)
    ep2 = _make_episode(T=5)
    ep3 = _make_episode(T=6)
    storage.add(ep1)
    storage.add(ep2)
    storage.add(ep3)

    assert len(storage) == 2
    assert list(storage) == [ep2, ep3]
    assert storage[0] is ep2
    assert storage[:1] == [ep2]
    assert repr(storage) == "ListStorage(episodes=2/2)"


def test_pluggable_list_storage_in_buffers_and_hydra():
    storage = ListStorage(max_size=3)
    replay = ReplayBuffer(storage=storage)
    assert replay.storage is storage
    assert replay.storage.max_size == 3

    unbounded_replay = ReplayBuffer(storage=ListStorage())
    assert unbounded_replay.storage.max_size is None
    unbounded_replay.add(_make_episode(T=4))
    assert "ReplayBuffer(episodes=1, total_steps=4)" == repr(unbounded_replay)

    rollout_storage = ListStorage()
    rollout = RolloutBuffer(storage=rollout_storage)
    assert rollout.storage is rollout_storage

    with pytest.raises(TypeError):
        ReplayBuffer()  # type: ignore[call-arg]

    with pytest.raises(TypeError):
        RolloutBuffer()  # type: ignore[call-arg]

    hydra_buf = instantiate(
        {
            "_target_": "wiskers.data.buffer.ReplayBuffer",
            "storage": {"_target_": "wiskers.data.storage.ListStorage", "max_size": 4},
        }
    )
    assert isinstance(hydra_buf, ReplayBuffer)
    assert isinstance(hydra_buf.storage, ListStorage)
    assert hydra_buf.storage.max_size == 4
