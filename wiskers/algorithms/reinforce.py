from typing import Any

import torch.nn as nn
from lightning.fabric import Fabric
from torch.optim import Adam

from wiskers.data.datamodule import TrajectoryDataModule


class REINFORCE(nn.Module):
    """
    REINFORCE Monte Carlo policy gradient algorithm module (Williams, 1992).
    "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning"

    Architecture:
        Policy - Stochastic policy pi(a | s) parameterized over continuous or discrete actions,
                 with an optional state-value baseline b(s) for variance reduction.

    Training objective (on-policy policy gradient):
        L = -E[log pi(a_t | s_t) * (G_t - b(s_t))]

    Args:
        learning_rate (float): Learning rate for the policy optimiser.
        gamma (float): Discount factor for Monte Carlo return computation.
    """

    def __init__(
        self,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
    ) -> None:
        super().__init__()

        self.learning_rate = learning_rate
        self.gamma = gamma

    def configure_optimizers(self) -> Adam:
        return Adam(self.parameters(), lr=self.learning_rate)

    def fit(self, fabric: Fabric, datamodule: TrajectoryDataModule, **kwargs: Any) -> dict[str, float]:
        raise NotImplementedError("REINFORCE training loop is not implemented yet.")
