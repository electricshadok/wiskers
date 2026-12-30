import os
import pathlib
import tempfile
from unittest.mock import patch

import pytest
import torch
from hydra.utils import instantiate
from lightning.fabric import Fabric
from safetensors.torch import load_file

from wiskers.algorithms.ppo import PPO
from wiskers.algorithms.reinforce import REINFORCE
from wiskers.data.buffer import RolloutBuffer
from wiskers.data.sampler import SamplerWithoutReplacement
from wiskers.pipeline.callbacks import BestCheckpointer
from wiskers.pipeline.config import load_config
from wiskers.pipeline.train import TrainCLI


def test_load_config_defaults_inheritance():
    cfg = load_config("training/wm_car_racing")
    assert "data_module" in cfg
    assert cfg.data_module.batch_size == 16
    assert cfg.algorithm._target_ == "wiskers.algorithms.wm.WorldModels"
    assert cfg.algorithm.mdn_rnn.action_size == 3
    assert "defaults" not in cfg


def test_load_config_wm_franka_kitchen_override():
    cfg = load_config("training/wm_franka_kitchen")
    assert "data_module" in cfg
    assert cfg.algorithm._target_ == "wiskers.algorithms.wm.WorldModels"
    assert cfg.algorithm.mdn_rnn.action_size == 9
    assert cfg.algorithm.controller.action_size == 9
    assert "defaults" not in cfg


def test_load_config_override_dataset_param():
    test_yaml = """
defaults:
  - dataset: car_racing

data_module:
  batch_size: 64
  buffer:
    storage:
      max_size: 200
"""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        f.write(test_yaml)
        f.flush()
        cfg = load_config(f.name)
        assert cfg.data_module.batch_size == 64
        assert cfg.data_module.buffer.storage.max_size == 200
        # Untouched default fields are preserved
        assert cfg.data_module.buffer.sampler.num_steps == 50


def test_load_config_cli_overrides():
    cfg = load_config(
        "training/wm_car_racing",
        overrides=["dataset=breakout", "training.max_epochs=42", "data_module.buffer.sampler.num_steps=32"],
    )
    assert cfg.data_module.collector.env._target_ == "wiskers.envs.breakout.env.BreakoutEnv"
    assert cfg.training.max_epochs == 42
    assert cfg.data_module.buffer.sampler.num_steps == 32
    assert cfg.data_module.collector.min_steps == 32


def test_train_cli_fast_dev_run_does_not_create_pipeline_folders():
    with tempfile.TemporaryDirectory() as tmpdir:
        cli = TrainCLI("training/wm_car_racing")
        cli.config.tensor_board_logger.root_dir = tmpdir
        cli.config.fabric.accelerator = "cpu"

        with patch.object(cli.model, "fit", return_value={}) as mock_fit:
            fabric = cli.run(fast_dev_run=True)
            assert isinstance(fabric, Fabric)
            mock_fit.assert_called_once()
            _, kwargs = mock_fit.call_args
            assert kwargs["max_epochs"] == 1
            assert kwargs["limit_train_batches"] == 1
            assert kwargs["limit_val_batches"] == 1
            # TrainCLI has no loggers or checkpoints
            assert os.listdir(tmpdir) == []


def test_train_pipeline_cli_creates_folders_and_runs_pipeline():
    with tempfile.TemporaryDirectory() as tmpdir:
        cli = TrainCLI("training/wm_car_racing")
        cli.config.tensor_board_logger.root_dir = tmpdir
        cli.config.fabric.accelerator = "cpu"

        # Nothing should be created before run()
        assert cli.logger is None
        assert cli.checkpointer is None
        assert os.listdir(tmpdir) == []

        # Running with quick_run=True sets up pipeline and directories
        with (
            patch.object(cli.model, "fit", return_value={}) as mock_fit,
            patch.object(cli.model, "evaluate", return_value={}) as mock_eval,
        ):
            cli.run(quick_run=True)
            mock_fit.assert_called_once()
            mock_eval.assert_called_once()
            assert cli.logger is not None
            assert cli.checkpointer is not None
            checkpoint_dir = os.path.join(cli.logger.log_dir, "checkpoints")
            assert os.path.exists(checkpoint_dir)

            # Fully resolved config is saved for reproducibility
            saved_config_path = os.path.join(cli.logger.log_dir, "config.yaml")
            assert os.path.exists(saved_config_path)
            loaded = load_config(saved_config_path)
            assert "data_module" in loaded
            assert "algorithm" in loaded


@pytest.mark.parametrize(
    "artifacts", [("config.yaml",), ("checkpoints/best.ckpt",), ("config.yaml", "checkpoints/best.safetensors")]
)
def test_train_cli_preserves_previous_run(tmp_path, artifacts):
    run_dir = tmp_path / "wm" / "baseline"
    for artifact in artifacts:
        path = run_dir / artifact
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"previous run")

    cli = TrainCLI("training/wm_car_racing")
    cli.config.tensor_board_logger.root_dir = str(tmp_path)
    cli.config.tensor_board_logger.version = "baseline"
    with (
        patch.object(cli.model, "fit") as fit,
        patch.object(cli.model, "evaluate"),
        patch.object(cli.datamodule.collector, "close", wraps=cli.datamodule.collector.close) as close,
        pytest.raises(FileExistsError, match="tensor_board_logger.version"),
    ):
        cli.run(quick_run=True)

    fit.assert_not_called()
    close.assert_called_once()
    assert cli.logger is None
    assert cli.checkpointer is None
    for artifact in artifacts:
        assert (run_dir / artifact).read_bytes() == b"previous run"


def test_train_cli_accepts_empty_checkpoint_directory(tmp_path):
    checkpoint_dir = tmp_path / "wm" / "version_0" / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    cli = TrainCLI("training/wm_car_racing")
    try:
        cli.config.tensor_board_logger.root_dir = str(tmp_path)
        cli.config.tensor_board_logger.version = 0
        cli._setup_logging_and_checkpointing()
        assert (checkpoint_dir.parent / "config.yaml").is_file()
        assert cli.checkpointer is not None
        assert pathlib.Path(cli.checkpointer.dirpath) == checkpoint_dir
    finally:
        cli._close_collector()


def test_load_config_with_custom_config_path():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create custom dataset config: <tmpdir>/dataset/custom.yaml
        dataset_dir = os.path.join(tmpdir, "dataset")
        os.makedirs(dataset_dir)
        with open(os.path.join(dataset_dir, "custom.yaml"), "w") as f:
            f.write("seed: 123\ncustom_key: custom_value\n")

        # Create custom training config: <tmpdir>/training/exp.yaml
        train_dir = os.path.join(tmpdir, "training")
        os.makedirs(train_dir)
        with open(os.path.join(train_dir, "exp.yaml"), "w") as f:
            f.write("defaults:\n  - dataset: custom\n  - _self_\nseed: 456\n")

        cfg = load_config("training/exp", config_path=tmpdir)
        assert cfg.custom_key == "custom_value"
        assert cfg.seed == 456


def test_train_pipeline_export_models_reloads_best_checkpoint(tmp_path):
    cli = TrainCLI("training/wm_car_racing")
    try:
        best_ckpt_path = tmp_path / "best.ckpt"
        best_state = {k: v.clone() for k, v in cli.model.state_dict().items()}
        Fabric(accelerator="cpu").save(str(best_ckpt_path), {"model": best_state})

        # Simulate worse last-epoch weights remaining in cli.model after fit()
        with torch.no_grad():
            for param in cli.model.parameters():
                param.fill_(99.0)

        cli.config.export_safetensors = True
        cli.checkpointer = BestCheckpointer(str(tmp_path))
        cli.checkpointer.best_model_path = str(best_ckpt_path)
        cli._export_models()

        st_path = pathlib.Path(best_ckpt_path).with_suffix(".safetensors")
        assert st_path.exists()
        exported = load_file(str(st_path))
        for key, tensor in exported.items():
            assert torch.equal(tensor, best_state[key]), f"Mismatch for {key}"
    finally:
        cli._close_collector()


def test_load_config_ppo_inverted_pendulum_replaces_buffer_and_sampler():
    cfg = load_config("training/ppo_inverted_pendulum")
    assert cfg.algorithm._target_ == "wiskers.algorithms.ppo.PPO"
    assert cfg.data_module.buffer._target_ == "wiskers.data.buffer.RolloutBuffer"
    assert cfg.data_module.buffer.storage._target_ == "wiskers.data.storage.ListStorage"
    assert cfg.data_module.buffer.storage.max_size is None
    assert cfg.data_module.buffer.sampler._target_ == "wiskers.data.sampler.SamplerWithoutReplacement"
    assert cfg.data_module.buffer.sampler.num_steps == 1
    assert cfg.data_module.collector.min_steps == 1
    assert cfg.data_module.batch_size == 64
    assert cfg.data_module.num_workers == 0

    buffer = instantiate(cfg.data_module.buffer)
    assert isinstance(buffer, RolloutBuffer)
    assert isinstance(buffer.sampler, SamplerWithoutReplacement)
    assert buffer.sampler.num_steps == 1

    algo = instantiate(cfg.algorithm)
    assert isinstance(algo, PPO)


def test_load_config_reinforce_inverted_pendulum():
    cfg = load_config("training/reinforce_inverted_pendulum")
    assert cfg.algorithm._target_ == "wiskers.algorithms.reinforce.REINFORCE"
    assert cfg.data_module.buffer._target_ == "wiskers.data.buffer.RolloutBuffer"
    assert cfg.data_module.buffer.storage._target_ == "wiskers.data.storage.ListStorage"
    assert cfg.data_module.buffer.storage.max_size is None
    assert cfg.data_module.buffer.sampler._target_ == "wiskers.data.sampler.SamplerWithoutReplacement"
    assert cfg.tensor_board_logger.name == "reinforce"

    buffer = instantiate(cfg.data_module.buffer)
    assert isinstance(buffer, RolloutBuffer)
    assert isinstance(buffer.sampler, SamplerWithoutReplacement)

    algo = instantiate(cfg.algorithm)
    assert isinstance(algo, REINFORCE)


def test_load_config_replaces_node_when_target_changes(tmp_path):
    # Changing _target_ on a nested node drops stale kwargs from the previous class
    swap_yaml = tmp_path / "swap_sampler.yaml"
    swap_yaml.write_text(
        """defaults:
  - dataset: car_racing
  - _self_

data_module:
  buffer:
    sampler:
      _target_: wiskers.data.sampler.SamplerWithoutReplacement
      num_steps: 2
      shuffle: false
"""
    )
    cfg = load_config(str(swap_yaml))
    assert cfg.data_module.buffer._target_ == "wiskers.data.buffer.ReplayBuffer"
    assert cfg.data_module.buffer.storage.max_size == 1000
    assert cfg.data_module.buffer.sampler._target_ == "wiskers.data.sampler.SamplerWithoutReplacement"
    assert cfg.data_module.buffer.sampler.num_steps == 2
    assert cfg.data_module.buffer.sampler.shuffle is False

    # Swapping from SamplerWithoutReplacement -> RecencyWeightedSampler drops shuffle and drop_last
    reswap_yaml = tmp_path / "reswap_sampler.yaml"
    reswap_yaml.write_text(
        """defaults:
  - training: ppo_inverted_pendulum
  - _self_

data_module:
  buffer:
    sampler:
      _target_: wiskers.data.sampler.RecencyWeightedSampler
      num_steps: 8
      recency_factor: 1.5
"""
    )
    cfg2 = load_config(str(reswap_yaml))
    assert cfg2.data_module.buffer.sampler._target_ == "wiskers.data.sampler.RecencyWeightedSampler"
    assert "shuffle" not in cfg2.data_module.buffer.sampler
    assert "drop_last" not in cfg2.data_module.buffer.sampler
    assert cfg2.data_module.buffer.sampler.recency_factor == 1.5
    sampler = instantiate(cfg2.data_module.buffer.sampler)
    assert sampler.num_steps == 8
