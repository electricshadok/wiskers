"""
Model-agnostic inference backends for loading serialized artifacts:

- Lightning Fabric Checkpoints (``.ckpt``)
- SafeTensors serialized models (``.safetensors``)
- ONNX Runtime graphs (``.onnx``)
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Sequence

import torch
import torch.nn as nn
from safetensors.torch import load_model


if TYPE_CHECKING:
    import onnxruntime as ort


class InferenceBackend(ABC):
    """Abstract base class for loading a serialized model artifact for inference."""

    ext: str

    @abstractmethod
    def load(self, filepath: str) -> Any:
        """Load a model or inference session from ``filepath``."""
        ...


class CheckpointInference(InferenceBackend):
    """Load a Lightning Fabric checkpoint (``.ckpt``) into a PyTorch ``nn.Module`` in eval mode."""

    ext = "ckpt"

    def __init__(self, model: nn.Module, state_key: str = "model") -> None:
        self.model = model
        self.state_key = state_key

    def load(self, filepath: str) -> nn.Module:
        checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict) or self.state_key not in checkpoint:
            raise KeyError(f"Checkpoint '{filepath}' is missing expected key '{self.state_key}'.")
        self.model.load_state_dict(checkpoint[self.state_key])
        self.model.eval()
        print(f"Loaded checkpoint from {filepath}")
        return self.model


class SafeTensorInference(InferenceBackend):
    """Load ``.safetensors`` weights into a PyTorch ``nn.Module`` in eval mode."""

    ext = "safetensors"

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    def load(self, filepath: str) -> nn.Module:
        load_model(self.model, filepath)
        self.model.eval()
        return self.model


class ONNXInference(InferenceBackend):
    """Load an ``.onnx`` graph into an ONNX Runtime ``InferenceSession``."""

    ext = "onnx"

    def __init__(self, providers: Sequence[str] | None = None) -> None:
        self.providers = list(providers) if providers is not None else ["CPUExecutionProvider"]

    def load(self, filepath: str) -> "ort.InferenceSession":
        import onnxruntime as ort

        return ort.InferenceSession(filepath, providers=self.providers)
