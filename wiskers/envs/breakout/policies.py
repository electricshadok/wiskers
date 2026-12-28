"""
Policies for ALE/Breakout environment.
"""

import random
from collections.abc import Sequence

import torch
from tensordict import TensorDict

from wiskers.controllers.policy import DiscretePolicy
from wiskers.envs.action_spec import DiscreteActionSpec
from wiskers.nn.heads import CategoricalActor


class BreakoutRandomPolicy(DiscretePolicy):
    """
    Uniform random exploration for Breakout with periodic FIRE to unstick the ball.

    Args:
        action_spec: Discrete action specification provided by the environment.
        fire_frequency: Step interval at which to emit ``FIRE`` (action ``1``).
    """

    def __init__(self, action_spec: DiscreteActionSpec, fire_frequency: int = 30) -> None:
        super().__init__(action_spec)
        self.fire_frequency = fire_frequency

    def forward(self, obs: TensorDict, step: int = 0) -> torch.Tensor:
        if step % self.fire_frequency == 0:
            return torch.tensor([1], dtype=self.action_spec.dtype)  # FIRE
        return self.action_spec.sample()


class BreakoutHeuristicPolicy(DiscretePolicy):
    """
    Heuristic policy that tracks ball movement using ALE RAM state in ``obs["ram"]``.

    RAM addresses for Breakout:
        72  : paddle x-coordinate
        99  : ball x-coordinate
        101 : ball y-coordinate

    Args:
        action_spec: Discrete action specification provided by the environment.
        epsilon: Probability of selecting a random action instead of tracking the ball.
    """

    def __init__(self, action_spec: DiscreteActionSpec, epsilon: float = 0.1) -> None:
        super().__init__(action_spec)
        self.epsilon = epsilon

    def forward(self, obs: TensorDict, step: int = 0) -> torch.Tensor:
        if random.random() < self.epsilon or "ram" not in obs.keys():
            return torch.tensor([1], dtype=self.action_spec.dtype) if step == 0 else self.action_spec.sample()

        ram = obs["ram"]
        paddle_x = int(ram[72].item())
        ball_x = int(ram[99].item())
        ball_y = int(ram[101].item())

        # If ball is waiting to be served or just reset, press FIRE
        if ball_y == 0 or step == 0:
            return torch.tensor([1], dtype=self.action_spec.dtype)  # FIRE

        # Track the ball with the paddle
        if paddle_x < ball_x - 2:
            return torch.tensor([2], dtype=self.action_spec.dtype)  # RIGHT
        if paddle_x > ball_x + 2:
            return torch.tensor([3], dtype=self.action_spec.dtype)  # LEFT
        return torch.tensor([random.choice([0, 2, 3])], dtype=self.action_spec.dtype)


class BreakoutNeuralPolicy(DiscretePolicy):
    """
    Minimal trainable policy for Breakout: flattened pixels → MLP → categorical logits.

    Samples from the categorical distribution in train mode and takes the argmax in eval mode.

    Args:
        action_spec: Discrete action specification provided by the environment.
        image_size: Transformed observation shape ``(C, H, W)``.
        hidden_size: MLP hidden width.
        num_layers: Number of MLP hidden layers.
    """

    def __init__(
        self,
        action_spec: DiscreteActionSpec,
        image_size: Sequence[int],
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__(action_spec)
        c, h, w = image_size
        self.actor = CategoricalActor(
            feat_size=c * h * w,
            num_actions=self.action_spec.n,
            hidden_size=hidden_size,
            num_layers=num_layers,
        )

    def forward(self, obs: TensorDict, step: int = 0) -> torch.Tensor:
        feat = obs["render"].flatten(start_dim=-3)
        if self.training:
            action = self.actor.dist(feat).sample()
        else:
            action = self.actor(feat).argmax(dim=-1)
        return action.view(-1)
