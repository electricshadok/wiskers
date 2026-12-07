import os
import pathlib

import torch.nn as nn
from lightning.fabric import Fabric

from wiskers.pipeline.callbacks import BestCheckpointer, EarlyStopper


def test_best_checkpointer_min_and_max(tmp_path):
    fabric = Fabric(accelerator="cpu")
    model = nn.Linear(4, 2)

    min_ckpt = BestCheckpointer(str(tmp_path / "min"), monitor="val_loss", mode="min")
    os.makedirs(min_ckpt.dirpath, exist_ok=True)
    assert min_ckpt.step(fabric, 0, {"val_loss": 1.0}, {"model": model})
    first_path = pathlib.Path(min_ckpt.best_model_path)
    assert first_path.exists()

    # Worse score does not overwrite
    assert not min_ckpt.step(fabric, 1, {"val_loss": 1.5}, {"model": model})
    assert pathlib.Path(min_ckpt.best_model_path) == first_path

    # Better score saves new file and removes old one
    assert min_ckpt.step(fabric, 2, {"val_loss": 0.5}, {"model": model})
    second_path = pathlib.Path(min_ckpt.best_model_path)
    assert second_path.exists()
    assert not first_path.exists()

    # Max mode handles '/' in metric names safely
    max_ckpt = BestCheckpointer(str(tmp_path / "max"), monitor="val/mean_return", mode="max")
    os.makedirs(max_ckpt.dirpath, exist_ok=True)
    assert max_ckpt.step(fabric, 0, {"val/mean_return": 10.0}, {"model": model})
    assert "val_mean_return" in max_ckpt.best_model_path
    assert not max_ckpt.step(fabric, 1, {"val/mean_return": 8.0}, {"model": model})
    assert max_ckpt.step(fabric, 2, {"val/mean_return": 15.0}, {"model": model})


def test_early_stopper_min_and_max():
    stopper_min = EarlyStopper(monitor="val_loss", mode="min", patience=2, min_delta=0.1)
    assert not stopper_min.step({"val_loss": 1.0})
    assert not stopper_min.step({"val_loss": 0.95})  # not better by min_delta=0.1 (bad_epochs=1)
    assert stopper_min.step({"val_loss": 0.92})  # bad_epochs=2 -> stop

    stopper_max = EarlyStopper(monitor="val/mean_return", mode="max", patience=2, min_delta=0.5)
    assert not stopper_max.step({"val/mean_return": 10.0})
    assert not stopper_max.step({"val/mean_return": 11.0})  # improved -> reset bad_epochs=0
    assert not stopper_max.step({"val/mean_return": 11.2})  # bad_epochs=1
    assert stopper_max.step({"val/mean_return": 10.9})  # bad_epochs=2 -> stop
