from types import SimpleNamespace

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer
from lightning.fabric import Fabric
from onnx import TensorProto, helper
from safetensors.torch import save_model

from wiskers.data.buffer import RolloutBuffer
from wiskers.envs.action_spec import BoundedActionSpec
from wiskers.envs.inverted_pendulum.policies import InvertedPendulumNeuralPolicy
from wiskers.pipeline.backends import CheckpointInference, ONNXInference, SafeTensorInference
from wiskers.pipeline.play import PlayCLI


def test_checkpoint_inference_loads_eval_module(tmp_path):
    torch.manual_seed(0)
    source = nn.Linear(4, 2)
    ckpt_path = tmp_path / "model.ckpt"
    Fabric(accelerator="cpu").save(str(ckpt_path), {"model": source})

    target = nn.Linear(4, 2)
    backend = CheckpointInference(model=target)
    loaded = backend.load(str(ckpt_path))

    assert backend.ext == "ckpt"
    assert loaded is target
    assert not loaded.training

    source.eval()
    x = torch.randn(3, 4)
    with torch.inference_mode():
        assert torch.equal(loaded(x), source(x))

    with pytest.raises(KeyError, match="missing expected key 'missing'"):
        CheckpointInference(model=target, state_key="missing").load(str(ckpt_path))


def test_safetensor_inference_loads_eval_module(tmp_path):
    torch.manual_seed(0)
    source = nn.Linear(4, 2)
    st_path = tmp_path / "weights.safetensors"
    save_model(source, str(st_path))

    target = nn.Linear(4, 2)
    backend = SafeTensorInference(model=target)
    loaded = backend.load(str(st_path))

    assert backend.ext == "safetensors"
    assert loaded is target
    assert not loaded.training

    source.eval()
    x = torch.randn(3, 4)
    with torch.inference_mode():
        assert torch.equal(loaded(x), source(x))


def test_onnx_inference_loads_session(tmp_path):
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    relu = helper.make_node("Relu", inputs=["x"], outputs=["y"])
    graph = helper.make_graph([relu], "relu", [x_info], [y_info])
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    onnx_path = tmp_path / "relu.onnx"
    onnx.save(onnx_model, str(onnx_path))

    backend = ONNXInference(providers=["CPUExecutionProvider"])
    session = backend.load(str(onnx_path))

    assert backend.ext == "onnx"
    x = np.array([[-1.0, 2.0, -3.0, 4.0]], dtype=np.float32)
    out = session.run(None, {"x": x})[0]
    assert np.allclose(out, np.maximum(x, 0.0))


def test_play_cli_rolls_out_controller(tmp_path, monkeypatch):
    monkeypatch.setattr(
        MujocoRenderer,
        "render",
        lambda self, *args, **kwargs: np.zeros((self.height, self.width, 3), dtype=np.uint8),
    )

    policy = InvertedPendulumNeuralPolicy(BoundedActionSpec.from_range(low=-3.0, high=3.0, dim=1))
    st_path = tmp_path / "pendulum_policy.safetensors"
    save_model(policy, str(st_path))

    cfg_path = tmp_path / "play.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "seed: 0",
                f"checkpoint_path: {st_path}",
                "eval_episodes: 2",
                "transform:",
                "  _target_: wiskers.data.transforms.EpisodeToTensor",
                "  render_shape: [3, 64, 64]",
                "  render_range: [0.0, 1.0]",
                "data_module:",
                "  collector:",
                "    env:",
                "      _target_: wiskers.envs.inverted_pendulum.env.InvertedPendulumEnv",
                "      obs_keys: [render, \"state:qpos\", \"state:qvel\"]",
                "    max_steps: 5",
                "backend:",
                "  _target_: wiskers.pipeline.backends.SafeTensorInference",
                "  model:",
                "    _target_: wiskers.envs.inverted_pendulum.policies.InvertedPendulumNeuralPolicy",
                "    action_spec:",
                "      _target_: wiskers.envs.action_spec.BoundedActionSpec.from_range",
                "      low: -3.0",
                "      high: 3.0",
                "      dim: 1",
            ]
        )
    )

    cli = PlayCLI(str(cfg_path))
    buffer = cli.run()

    assert isinstance(buffer, RolloutBuffer)
    assert buffer.num_episodes == 2
    assert 2 <= buffer.num_steps <= 10
    assert buffer[0].action.shape[1:] == (1,)

    # Controller resolution supports both direct Controller and `.controller` attribute
    assert PlayCLI._resolve_controller(policy) is policy
    wrapper = SimpleNamespace(controller=policy)
    assert PlayCLI._resolve_controller(wrapper) is policy

    with pytest.raises(TypeError, match="must implement Controller or expose a .controller attribute"):
        PlayCLI._resolve_controller(nn.Linear(2, 2))
