"""
PyTorch IterableDataset backed by a Buffer.

Wraps the buffer in a thin Dataset so it can be used with a standard
DataLoader. Each iteration yields one Episode chunk of length num_steps.

For stateless with-replacement samplers (``UniformChunkSampler``,
``RecencyWeightedSampler``), the dataset streams samples indefinitely — control
epoch length in the training loop (e.g. step or batch limits). For finite
samplers (``SamplerWithoutReplacement``), iteration ends cleanly via
``StopIteration`` after a single pass over the buffer.

    sampler   = UniformChunkSampler(num_steps=50)
    buffer    = ReplayBuffer(storage=ListStorage(max_size=1000), sampler=sampler)
    transform = EpisodeToTensor(render_shape=(3, 64, 64), render_range=(0.0, 1.0))
    dataset   = TrajectoryDataset(buffer=buffer, transform=transform)
    loader    = DataLoader(dataset, batch_size=32, num_workers=0)

Note: num_workers must be 0 (or handled carefully) because the buffer
lives in the main process. Worker forks receive a snapshot of the buffer
at fork time and will not see new episodes added during training.
"""

from torch.utils.data import IterableDataset

from wiskers.data.buffer import Buffer
from wiskers.data.transforms import EpisodeToTensor


class TrajectoryDataset(IterableDataset):
    """
    IterableDataset that draws chunks from a Buffer using ``buffer.sampler``.

    Streams indefinitely for with-replacement samplers and stops after one full
    pass when ``buffer.sampler`` raises ``StopIteration``. The DataLoader
    collates yielded chunks into batches of shape ``(B, T, ...)``.

    Args:
        buffer (Buffer): Episode buffer configured with a sampler.
        transform (EpisodeToTensor): Transform converting an Episode chunk into tensors.
    """

    def __init__(
        self,
        buffer: Buffer,
        transform: EpisodeToTensor,
    ) -> None:
        super().__init__()
        if buffer.sampler is None:
            raise ValueError("TrajectoryDataset requires buffer.sampler to be configured.")
        self.buffer = buffer
        self.transform = transform

    def __iter__(self):
        assert self.buffer.sampler is not None
        self.buffer.sampler.reset()
        while True:
            if self.buffer.is_empty:
                raise RuntimeError("TrajectoryDataset: buffer is empty. Add episodes before starting training.")
            try:
                chunk = self.buffer.sample(batch_size=1)[0]
            except StopIteration:
                return
            yield self.transform(chunk)
