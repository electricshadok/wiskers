import lightning as L
from torch.optim import Adam


class PPO(L.LightningModule):
    """
    Lightning module for PPO (Schulman et al., 2017).
    "Proximal Policy Optimization Algorithms"
    https://arxiv.org/abs/1707.06347

    Architecture:
        Actor  - Stochastic policy pi(a | s) parameterized over continuous or discrete actions.
        Critic - Value function V(s) estimating expected discounted return.

    Training objective:
        L = L_clip + c1 * L_value - c2 * H(pi)

    Args:
        learning_rate (float): Learning rate for the joint optimiser.
    """

    def __init__(
        self,
        learning_rate: float = 3e-4,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate

    def configure_optimizers(self):
        return Adam(self.parameters(), lr=self.learning_rate)
