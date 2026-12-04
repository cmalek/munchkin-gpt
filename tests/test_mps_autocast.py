"""MPS is its own device type, and autocast starts for it."""

from pathlib import Path

import torch
from click.testing import CliRunner

from munchkin.cli import cli
from munchkin.generate import GPTGenerator
from munchkin.settings import InferenceSettings


def test_mps_device_type_is_mps():
    settings = InferenceSettings(_env_file=None, device="mps", dtype="float32")
    assert settings.device_type == "mps"


def test_cuda_device_type_strips_the_index():
    settings = InferenceSettings(_env_file=None, device="cuda:1", dtype="float32")
    assert settings.device_type == "cuda"


def test_mps_float16_autocast_starts():
    settings = InferenceSettings(_env_file=None, device="mps", dtype="float16")
    with settings.context:
        assert torch.is_autocast_enabled("mps")
        assert torch.get_autocast_dtype("mps") == torch.float16


def test_mps_keeps_requested_bfloat16():
    settings = InferenceSettings(_env_file=None, device="mps", dtype="bfloat16")
    assert settings.dtype == "bfloat16"
    with settings.context:
        assert torch.get_autocast_dtype("mps") == torch.bfloat16


def test_cpu_context_does_not_autocast():
    settings = InferenceSettings(_env_file=None, device="cpu", dtype="float32")
    assert settings.device_type == "cpu"
    with settings.context:
        assert not torch.is_autocast_enabled("cpu")
        assert not torch.is_autocast_enabled("mps")


def test_generator_mps_autocast_starts():
    generator = GPTGenerator.__new__(GPTGenerator)
    generator.device = "mps"
    with generator.context:
        assert torch.is_autocast_enabled("mps")


def test_generate_command_uses_the_configured_device(monkeypatch):
    name = "pytest-device"
    env = Path("etc/training") / f"{name}.env"
    checkpoint = Path("models") / name / "checkpoint.pt"
    env.write_text(
        "DATASET=shakespeare_char\nDEVICE=cpu\nDTYPE=float32\n",
        encoding="utf-8",
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"")
    captured: dict[str, str] = {}

    class FakeGenerator:
        def __init__(self, model_name: str, device: str = "cuda", **kwargs):
            captured["model_name"] = model_name
            captured["device"] = device

        def generate(self, prompt: str, max_tokens: int) -> str:
            return "ok"

    monkeypatch.setattr("munchkin.cli.model.GPTGenerator", FakeGenerator)
    try:
        result = CliRunner().invoke(cli, ["model", "generate", name])
        assert result.exit_code == 0, result.output
        assert captured["device"] == "cpu"
    finally:
        env.unlink(missing_ok=True)
        checkpoint.unlink(missing_ok=True)
        checkpoint.parent.rmdir()
