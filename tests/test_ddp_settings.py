"""torchrun's environment configures DDP, and a bad split is a ValueError."""

import pytest

from munchkin.settings import TrainingSettings


def settings(**overrides) -> TrainingSettings:
    base = dict(
        _env_file=None,
        dataset="shakespeare_char",
        device="cpu",
        dtype="float32",
        batch_size=2,
        block_size=4,
        gradient_accumulation_steps=8,
    )
    base.update(overrides)
    return TrainingSettings(**base)


def test_torchrun_env_sets_ddp_ranks(monkeypatch):
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "4")
    configured = settings()
    assert configured.ddp is True
    assert configured.ddp_rank == 1
    assert configured.ddp_local_rank == 1
    assert configured.ddp_world_size == 4
    assert configured.device == "cuda:1"
    assert configured.gradient_accumulation_steps == 2
    assert configured.tokens_per_iter == 8 * 2 * 4


def test_uneven_grad_accumulation_raises_value_error():
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        settings(ddp=True, ddp_world_size=2, gradient_accumulation_steps=3)
