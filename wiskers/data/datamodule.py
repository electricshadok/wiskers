"""
PyTorch Lightning DataModule for trajectory-based training.

Owns the Buffer and the TrajectoryDataset. Does NOT interact with the
environment — episode collection is the caller's responsibility (typically
done via a Lightning Callback after each epoch).

Usage:

    sampler = UniformChunkSampler(num_steps=50)
    buffer = ReplayBuffer(capacity_episodes=1000, sampler=sampler)
    transform = EpisodeToTensor(render_shape=(3, 64, 64), render_range=(0.0, 1.0))
    # ... populate buffer with seed episodes ...

    dm = TrajectoryDataModule(
        collector=collector,
        buffer=buffer,
        transform=transform,
        batch_size=32,
    )
    trainer = Trainer(...)
    trainer.fit(model, datamodule=dm)

    # After each epoch, add new episodes via a Callback:
    #   dm.buffer.add(new_episode)
"""

from typing import Any

import lightning as L
import torch
from torch.utils.data import DataLoader

from wiskers.data.buffer import Buffer
from wiskers.data.collector import Collector
from wiskers.data.dataset import TrajectoryDataset
from wiskers.data.transforms import EpisodeToTensor


def _collate_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate sample dicts by stacking both Tensor and TensorDict fields along dim 0."""
    return {key: torch.stack([s[key] for s in samples]) for key in samples[0]}


class TrajectoryDataModule(L.LightningDataModule):
    """
    LightningDataModule that serves trajectory chunks from a Buffer.

    Accepts a Collector to seed the Buffer during `setup()` if the buffer
    is empty, and allows online rollout callbacks to push new episodes dynamically
    during training.

    Args:
        collector (Collector): Collector to seed the buffer during setup().
        buffer (Buffer): Buffer (ReplayBuffer or RolloutBuffer) with a configured sampler.
        transform (EpisodeToTensor): Transform converting sampled Episode chunks into tensors.
        batch_size (int): Number of chunks per training batch (default: 32).
        num_workers (int): DataLoader workers (default: 0).
    """

    def __init__(
        self,
        collector: Collector,
        buffer: Buffer,
        transform: EpisodeToTensor,
        batch_size: int = 32,
        num_workers: int = 0,
    ) -> None:
        super().__init__()
        if buffer.sampler is None:
            raise ValueError("TrajectoryDataModule requires buffer.sampler to be configured.")
        if buffer.sampler.num_steps > collector.max_steps:
            raise ValueError(
                f"buffer.sampler.num_steps ({buffer.sampler.num_steps}) cannot be greater than "
                f"collector.max_steps ({collector.max_steps})."
            )
        if collector.min_steps < buffer.sampler.num_steps:
            raise ValueError(
                f"collector.min_steps ({collector.min_steps}) cannot be less than "
                f"buffer.sampler.num_steps ({buffer.sampler.num_steps}). Episodes shorter than "
                f"buffer.sampler.num_steps cannot be sampled."
            )

        self.buffer = buffer
        self.collector = collector
        self.transform = transform
        self.batch_size = batch_size
        self.num_workers = num_workers

        self._dataset: TrajectoryDataset | None = None

    @property
    def num_steps(self) -> int:
        """Return the sequence length configured on ``self.buffer.sampler``."""
        assert self.buffer.sampler is not None
        return self.buffer.sampler.num_steps

    @property
    def controller(self) -> Any:
        return self.collector.controller

    def setup(self, stage: str | None = None) -> None:
        if self.buffer.is_empty:
            self.collector.collect(self.buffer)

        self._dataset = TrajectoryDataset(
            buffer=self.buffer,
            transform=self.transform,
        )

    def train_dataloader(self) -> DataLoader:
        assert self._dataset is not None, "Call setup() before train_dataloader()"
        return DataLoader(
            self._dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            collate_fn=_collate_batch,
        )

    # NOTE: no held-out split yet — validation/test reuse the buffer.
    def val_dataloader(self) -> DataLoader:
        return self.train_dataloader()

    def test_dataloader(self) -> DataLoader:
        return self.train_dataloader()
