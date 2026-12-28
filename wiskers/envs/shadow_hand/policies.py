"""
Policies for Shadow Dexterous Hand manipulation environments.
"""

from collections.abc import Sequence

import torch
from tensordict import TensorDict

from wiskers.controllers.policy import ContinuousPolicy
from wiskers.envs.action_spec import BoundedActionSpec
from wiskers.nn.heads import ContinuousActor


class ShadowHandNeuralPolicy(ContinuousPolicy):
    """
    Minimal trainable policy for ShadowHand: flattened pixels -> MLP -> squashed Gaussian in (-1, 1).

    Samples in train mode and uses the mean in eval mode.

    Args:
        action_spec: Continuous action specification provided by the environment.
        image_size: Transformed observation shape ``(C, H, W)``.
        hidden_size: MLP hidden width.
        num_layers: Number of MLP hidden layers.
    """

    def __init__(
        self,
        action_spec: BoundedActionSpec,
        image_size: Sequence[int],
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__(action_spec)
        c, h, w = image_size
        self.actor = ContinuousActor(
            feat_size=c * h * w,
            action_size=self.action_spec.action_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
        )

    def forward(self, obs: TensorDict, step: int = 0) -> torch.Tensor:
        feat = obs["render"].flatten(start_dim=-3)
        return self.actor.sample(feat)[0] if self.training else self.actor(feat)[0]
