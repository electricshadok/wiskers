import math
from typing import Any, cast

import torch
import torch.nn as nn
from lightning.fabric import Fabric
from tensordict import TensorDict

from wiskers.algorithms.wm import WorldModels
from wiskers.data.buffer import ReplayBuffer
from wiskers.data.collector import Collector
from wiskers.data.datamodule import TrajectoryDataModule
from wiskers.data.episode import Episode
from wiskers.data.sampler import UniformChunkSampler
from wiskers.data.storage import ListStorage
from wiskers.data.transforms import EpisodeToTensor
from wiskers.nn.wm.world_models.controller import Controller
from wiskers.nn.wm.world_models.mdn_rnn import MDNRNN


def _make_episode(T: int = 12, H: int = 8, W: int = 8, C: int = 3, action_dim: int = 3) -> Episode:
    terminated = torch.zeros(T, 1, dtype=torch.bool)
    truncated = torch.zeros(T, 1, dtype=torch.bool)
    return Episode(
        obs=TensorDict({"render": torch.randint(0, 256, (T + 1, H, W, C), dtype=torch.uint8)}, batch_size=[T + 1]),
        action=torch.randn(T, action_dim, dtype=torch.float32),
        reward=torch.randn(T, 1, dtype=torch.float32),
        terminated=terminated,
        truncated=truncated,
    )


def test_world_models_init():
    encoder = nn.Linear(64, 32)
    decoder = nn.Linear(32, 64)
    mdn_rnn = MDNRNN(latent_size=32, action_size=3, hidden_size=256, num_gaussians=5)
    controller = Controller(latent_size=32, hidden_size=256, action_size=3)

    module = WorldModels(
        encoder=encoder,
        decoder=decoder,
        mdn_rnn=mdn_rnn,
        controller=controller,
        learning_rate=1e-3,
    )

    # Encoder, decoder, and controller should have requires_grad=False
    for param in module.encoder.parameters():
        assert not param.requires_grad
    for param in module.decoder.parameters():
        assert not param.requires_grad
    for param in module.controller.parameters():
        assert not param.requires_grad

    # MDN-RNN should be trainable
    for param in module.mdn_rnn.parameters():
        assert param.requires_grad

    opt = module.configure_optimizers()
    assert opt is not None


def test_world_models_fabric_fit_and_evaluate():
    torch.manual_seed(0)
    sampler = UniformChunkSampler(num_steps=4)
    buffer = ReplayBuffer(storage=ListStorage(max_size=10), sampler=sampler)
    buffer.add(_make_episode(T=12, H=8, W=8, C=3, action_dim=3))

    class DummyCollector:
        min_steps = 4
        max_steps = 20
        controller = None

    dm = TrajectoryDataModule(
        collector=cast(Collector, DummyCollector()),
        buffer=buffer,
        transform=EpisodeToTensor(render_shape=(3, 8, 8), render_range=(0.0, 1.0)),
        batch_size=2,
        num_workers=0,
    )

    encoder = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 16))
    decoder = nn.Sequential(nn.Linear(16, 3 * 8 * 8), nn.Unflatten(1, (3, 8, 8)))
    mdn_rnn = MDNRNN(latent_size=16, action_size=3, hidden_size=32, num_gaussians=2)
    controller = Controller(latent_size=16, hidden_size=32, action_size=3)
    module = WorldModels(
        encoder=encoder,
        decoder=decoder,
        mdn_rnn=mdn_rnn,
        controller=controller,
        learning_rate=1e-3,
    )

    encoder_before = [p.clone() for p in module.encoder.parameters()]
    mdn_before = [p.clone() for p in module.mdn_rnn.parameters()]

    fabric = Fabric(accelerator="cpu")
    fabric.launch()

    epoch_records: list[tuple[int, dict[str, float], dict[str, Any]]] = []

    def on_epoch_end(epoch: int, metrics: dict[str, float], state: dict[str, Any]) -> bool:
        epoch_records.append((epoch, metrics, state))
        return False

    fit_metrics = module.fit(
        fabric,
        dm,
        max_epochs=2,
        limit_train_batches=2,
        limit_val_batches=2,
        log_every_n_steps=1,
        on_epoch_end=on_epoch_end,
    )

    assert len(epoch_records) == 2
    assert [rec[0] for rec in epoch_records] == [0, 1]
    for _, _, state in epoch_records:
        assert "model" in state
        assert "optimizer" in state

    for key in ("train_loss", "train_mdn_loss", "train_done_loss", "val_loss", "val_mdn_loss", "val_done_loss"):
        assert key in fit_metrics
        assert math.isfinite(fit_metrics[key])

    for p_before, p_after in zip(encoder_before, module.encoder.parameters()):
        assert torch.equal(p_before, p_after)
    assert any(not torch.equal(p_before, p_after) for p_before, p_after in zip(mdn_before, module.mdn_rnn.parameters()))

    eval_metrics = module.evaluate(fabric, dm, limit_test_batches=2)
    for key in ("test_loss", "test_mdn_loss", "test_done_loss"):
        assert key in eval_metrics
        assert math.isfinite(eval_metrics[key])
