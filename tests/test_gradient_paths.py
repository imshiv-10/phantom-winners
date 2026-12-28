"""Checks on a tiny two-layer network, so that no model download is needed."""

import copy
from types import SimpleNamespace

import pytest
import torch

from phantom_winners.gradient_paths import (
    GRADIENT_PATHS,
    TARGET_LAYERS,
    add_lora,
    connect_path,
)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        for name in sorted(TARGET_LAYERS):
            setattr(self, name, torch.nn.Linear(8, 8, bias=False))

    def forward(self, x):
        for name in sorted(TARGET_LAYERS):
            x = torch.tanh(getattr(self, name)(x))
        return x


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=2)
        self.blocks = torch.nn.Sequential(Block(), Block())

    def forward(self, x):
        return self.blocks(x)


def run(path, dtype):
    """Output of writer and learner, and all adapter gradients, for one path."""
    torch.manual_seed(0)
    base = TinyModel().to(dtype).requires_grad_(False)
    writer = copy.deepcopy(base)
    lora = add_lora(writer, rank=2)
    for weight in lora.values():
        weight.B.normal_(std=0.1)
    learner = connect_path(path, writer, lora, lambda: copy.deepcopy(base))
    for weight in lora.values():
        weight.merge()

    x = torch.randn(5, 8, dtype=dtype)
    with torch.no_grad():
        written = writer(x)
    learned = learner(x)
    learned.float().pow(2).sum().backward()
    if path == "matched":
        for weight in lora.values():
            weight.pull_gradient()
    gradients = [g for w in lora.values() for g in (w.A.grad, w.B.grad)]
    return written, learned.detach(), torch.cat([g.flatten() for g in gradients])


@pytest.mark.parametrize("path", GRADIENT_PATHS)
def test_all_paths_agree_without_rounding(path):
    _, _, reference = run("matched", torch.float32)
    _, _, gradient = run(path, torch.float32)
    assert torch.allclose(gradient, reference, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("path", GRADIENT_PATHS)
def test_only_the_mismatched_path_changes_the_outputs(path):
    written, learned, _ = run(path, torch.bfloat16)
    assert torch.equal(written, learned) == (path != "mismatched")
