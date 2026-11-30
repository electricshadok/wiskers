"""
PyTorch IterableDataset backed by a Buffer.

Wraps the buffer in a thin Dataset so it can be used with a standard
DataLoader. Each iteration yields one Episode chunk of length num_steps.

The dataset streams samples indefinitely as an infinite generator.
Use the DataLoader's `batch_size` to control how many chunks form a batch,
and control training duration via Trainer `max_steps` or `limit_train_batches`.

    buffer    = ReplayBuffer(capacity_episodes=1000)
    sampler   = UniformChunkSampler(num_steps=50)
    transform = EpisodeToTensor(render_shape=(3, 64, 64), render_range=(0.0, 1.0))
    dataset   = TrajectoryDataset(buffer=buffer, sampler=sampler, transform=transform)
    loader    = DataLoader(dataset, batch_size=32, num_workers=0)

Note: num_workers must be 0 (or handled carefully) because the buffer
lives in the main process. Worker forks receive a snapshot of the buffer
at fork time and will not see new episodes added during training.
"""

from torch.utils.data import IterableDataset

from wiskers.data.buffer import Buffer
from wiskers.data.sampler import TrajectorySampler
from wiskers.data.transforms import EpisodeToTensor


class TrajectoryDataset(IterableDataset):
    """
    Infinite-stream IterableDataset that draws random chunks from a Buffer.

    Each call to __iter__ yields individual Episode chunks as tensor dicts indefinitely.
    The DataLoader collates these into batches of shape (B, T, ...).

    Args:
        buffer (Buffer): The episode buffer to sample from.
        sampler (TrajectorySampler): Sampling strategy to draw chunks.
        transform (EpisodeToTensor): Transform converting an Episode chunk into tensors.
    """

    def __init__(
        self,
        buffer: Buffer,
        sampler: TrajectorySampler,
        transform: EpisodeToTensor,
    ) -> None:
        super().__init__()
        self.buffer = buffer
        self.sampler = sampler
        self.transform = transform

    def __iter__(self):
        while True:
            if self.buffer.is_empty:
                raise RuntimeError("TrajectoryDataset: buffer is empty. Add episodes before starting training.")
            chunk = self.sampler.sample(self.buffer, batch_size=1)[0]
            yield self.transform(chunk)
