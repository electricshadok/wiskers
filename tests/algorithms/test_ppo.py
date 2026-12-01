import torch.nn as nn

from wiskers.algorithms.ppo import PPO


def test_ppo_init():
    module = PPO(learning_rate=1e-4)
    assert module.learning_rate == 1e-4

    module.dummy = nn.Parameter(nn.Linear(1, 1).weight)
    opt = module.configure_optimizers()
    assert opt is not None
