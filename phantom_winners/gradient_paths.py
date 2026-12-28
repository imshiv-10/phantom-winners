"""LoRA weights and the four gradient paths compared in the paper.

The answers are always written by the *merged* model: base weights plus adapter, added
up and rounded to bf16. The paths differ only in how the gradient is computed.

    mismatched  g1   a second copy (base + separate adapter) is trained. Its outputs
                     differ slightly from the model that wrote the answers.
    matched     g0   the merged model itself is differentiated.
    control_c   g_c  merged outputs, but the adapter gradients use the arithmetic of g1.
    control_f   g_f  merged outputs, but the whole backward pass uses the arithmetic of g1.
"""

import math

import torch
import torch.nn.functional as F

GRADIENT_PATHS = ("mismatched", "matched", "control_c", "control_f")

TARGET_LAYERS = {
    "q_proj", "k_proj", "v_proj", "o_proj",  # attention
    "gate_proj", "up_proj", "down_proj",  # feed-forward
}  # fmt: skip


class LoRAWeight:
    """A low-rank update of one linear layer: W = W0 + scale * B @ A."""

    def __init__(self, layer, rank, scale):
        device = layer.weight.device
        self.layer = layer
        self.scale = scale
        self.base = layer.weight.detach().cpu().clone()

        # Drawn on the CPU so that a seed gives the same start on every machine.
        a = torch.empty(rank, layer.in_features)
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.A = a.to(device)
        self.B = torch.zeros(layer.out_features, rank, device=device)
        self.A.grad = torch.zeros_like(self.A)
        self.B.grad = torch.zeros_like(self.B)

    def adapter_output(self, x, dtype):
        """The adapter's own contribution, computed in the model's precision."""
        hidden = F.linear(x, self.A.to(dtype))
        return (self.scale * F.linear(hidden, self.B.to(dtype))).to(dtype)

    @torch.no_grad()
    def merge(self):
        """Write W0 + scale * B @ A into the layer. The copy rounds it to bf16."""
        base = self.base.to(self.layer.weight.device).float()
        merged = base + self.scale * (self.B @ self.A)
        self.layer.weight.copy_(merged.to(self.base.dtype))

    @torch.no_grad()
    def pull_gradient(self):
        """Chain rule from the merged weight to A and B, ignoring the rounding."""
        gradient = self.layer.weight.grad.float()
        self.A.grad += self.scale * (self.B.T @ gradient)
        self.B.grad += self.scale * (gradient @ self.A.T)
        self.layer.weight.grad = None

    def train_adapter_directly(self):
        """Let autograd fill A.grad and B.grad instead of using pull_gradient."""
        self.layer.weight.requires_grad_(False)
        self.A.requires_grad_(True)
        self.B.requires_grad_(True)


def add_lora(model, rank=16, scale=2.0):
    """Create a LoRA weight for every attention and feed-forward projection."""
    weights = {}
    for name, module in model.named_modules():
        if name.split(".")[-1] in TARGET_LAYERS:
            weights[name] = LoRAWeight(module, rank, scale)
            module.weight.requires_grad_(True)
    assert len(weights) == len(TARGET_LAYERS) * model.config.num_hidden_layers
    return weights


def connect_path(path, writer, lora, load_model):
    """Set up one gradient path and return the model to differentiate."""
    if path == "matched":
        return writer

    for weight in lora.values():
        weight.train_adapter_directly()

    if path == "mismatched":
        learner = load_model()
        layers = dict(learner.named_modules())
        for name, weight in lora.items():
            layers[name].register_forward_hook(_separate_adapter(weight))
        return learner

    make_hook = {"control_c": _local_control, "control_f": _full_control}[path]
    for weight in lora.values():
        weight.layer.register_forward_hook(make_hook(weight))
    return writer


def _separate_adapter(weight):
    """g1: base output plus adapter output, never merged or rounded together."""

    def hook(module, inputs, output):
        return output + weight.adapter_output(inputs[0], output.dtype)

    return hook


def _local_control(weight):
    """g_c: keep the merged output and send only the adapter gradient through g1.

    Earlier layers still receive their gradient through the merged weight.
    """

    def hook(module, inputs, output):
        if not torch.is_grad_enabled():
            return output
        adapter = weight.adapter_output(inputs[0].detach(), output.dtype)
        return output + (adapter - adapter.detach())  # adds zero to the value

    return hook


def _full_control(weight):
    """g_f: keep the merged output and send the entire gradient through g1."""
    base = weight.base.to(weight.layer.weight.device)

    def hook(module, inputs, output):
        if not torch.is_grad_enabled():
            return output
        x = inputs[0]
        separate = F.linear(x, base) + weight.adapter_output(x, output.dtype)
        return output.detach() + (separate - separate.detach())

    return hook
