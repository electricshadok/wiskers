import torch.nn as nn

from wiskers.algorithms.reinforce import REINFORCE


def test_reinforce_init():
    module = REINFORCE(learning_rate=1e-4, gamma=0.95)
    assert module.learning_rate == 1e-4
    assert module.gamma == 0.95

    module.dummy = nn.Parameter(nn.Linear(1, 1).weight)
    opt = module.configure_optimizers()
    assert opt is not None
