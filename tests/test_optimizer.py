"""AdamW loads a checkpoint only when the run is a resume."""

import torch

from munchkin.model import GPT, GPTConfig
from munchkin.settings import TrainingSettings
from munchkin.train import OptimizerFactory


def tiny_model() -> GPT:
    return GPT(
        GPTConfig(
            block_size=8,
            vocab_size=32,
            n_layer=1,
            n_head=1,
            n_embd=8,
            dropout=0.0,
            bias=False,
        )
    )


def tiny_settings(init_from: str) -> TrainingSettings:
    return TrainingSettings(
        _env_file=None,
        dataset="shakespeare_char",
        device="cpu",
        dtype="float32",
        init_from=init_from,
        compile=False,
        wandb_log=False,
    )


def poisoned_checkpoint(model: GPT) -> dict:
    settings = tiny_settings("scratch")
    optimizer = OptimizerFactory.new(settings, model, checkpoint=None)
    for group in optimizer.param_groups:
        for param in group["params"]:
            param.grad = torch.zeros_like(param)
    optimizer.step()
    for state in optimizer.state.values():
        state["exp_avg"].fill_(3.5)
    return {"optimizer": optimizer.state_dict()}


def test_scratch_ignores_optimizer_checkpoint():
    model = tiny_model()
    checkpoint = poisoned_checkpoint(model)
    optimizer = OptimizerFactory.new(
        tiny_settings("scratch"), model, checkpoint=checkpoint
    )
    assert optimizer.state == {}


def test_resume_loads_optimizer_checkpoint():
    model = tiny_model()
    checkpoint = poisoned_checkpoint(model)
    optimizer = OptimizerFactory.new(
        tiny_settings("resume"), model, checkpoint=checkpoint
    )
    assert optimizer.state
    for state in optimizer.state.values():
        assert torch.all(state["exp_avg"] == 3.5)
