#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Qwen3 MoE utilities for quantization.

Unstacks the fused 3D expert weights (Qwen3MoeExperts: gate_up_proj / down_proj
stored as nn.Parameter of shape [num_experts, ..., hidden_dim]) into individual
nn.Linear layers so that msmodelslim's LinearQuantProcessor (which only handles
isinstance(submodule, nn.Linear)) can quantize the experts.

The replacement module keeps the exact same forward signature as
transformers' Qwen3MoeExperts.forward(hidden_states, top_k_index, top_k_weights)
so Qwen3MoeSparseMoeBlock.forward remains unchanged.
"""

import torch
from torch import nn
import torch.nn.functional as F
from transformers.activations import ACT2FN

from msmodelslim.utils.logging import get_logger

logger = get_logger(__name__)


class Qwen3MoeExpertMLP(nn.Module):
    """Single expert MLP with separate gate_proj, up_proj, down_proj nn.Linear layers."""

    def __init__(self, hidden_dim: int, intermediate_dim: int, act_fn):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)
        self.act_fn = act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.act_fn(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class Qwen3MoeExpertsMLP(nn.ModuleList):
    """Unpacked experts collection compatible with transformers Qwen3MoeExperts API.

    Inherits nn.ModuleList so each expert is registered at index path
    `mlp.experts.{i}.gate_proj` (NOT `mlp.experts.experts.{i}...`), matching
    the checkpoint layout vllm-ascend's qwen3_moe loader expects via
    fused_moe_make_expert_params_mapping (ckpt names: experts.{i}.gate_proj /
    up_proj / down_proj). Each gate_proj / up_proj / down_proj is an nn.Linear
    so msmodelslim's LinearQuantProcessor can match and quantize them.

    forward signature mirrors Qwen3MoeExperts.forward(hidden_states, top_k_index, top_k_weights).
    """

    def __init__(self, config):
        super().__init__(
            [
                Qwen3MoeExpertMLP(
                    config.hidden_size, config.moe_intermediate_size, ACT2FN[config.hidden_act]
                )
                for _ in range(config.num_experts)
            ]
        )
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            current_hidden_states = self[expert_idx](current_state)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        return final_hidden_states


def convert_qwen3_moe_experts_to_mlp(original_experts: nn.Module, config) -> Qwen3MoeExpertsMLP:
    """Convert a Qwen3MoeExperts (3D fused Parameter) into Qwen3MoeExpertsMLP (nn.ModuleList).

    Args:
        original_experts: transformers Qwen3MoeExperts with gate_up_proj / down_proj 3D Parameters
        config: model config (needs num_experts, hidden_size, moe_intermediate_size, hidden_act)

    Returns:
        Qwen3MoeExpertsMLP with weights copied from original_experts.
    """
    new_experts = Qwen3MoeExpertsMLP(config)
    target_device = original_experts.gate_up_proj.device
    target_dtype = original_experts.gate_up_proj.dtype
    with torch.no_grad():
        for expert_idx in range(config.num_experts):
            gate_up_weight = original_experts.gate_up_proj[expert_idx]
            gate_weight, up_weight = gate_up_weight.chunk(2, dim=0)
            new_experts[expert_idx].gate_proj.weight.copy_(gate_weight)
            new_experts[expert_idx].up_proj.weight.copy_(up_weight)
            new_experts[expert_idx].down_proj.weight.copy_(
                original_experts.down_proj[expert_idx]
            )
            new_experts[expert_idx].to(device=target_device, dtype=target_dtype)
    return new_experts


def convert_qwen3_moe_block_experts(model: nn.Module, config) -> None:
    """In-place replace every layer's mlp.experts (3D fused) with Qwen3MoeExpertsMLP.

    Idempotent: layers already converted (Qwen3MoeExpertsMLP) are skipped.
    """
    num_layers = getattr(config, 'num_hidden_layers', None)
    if num_layers is None:
        return
    converted = 0
    for layer_idx in range(num_layers):
        try:
            decoder = model.model.layers[layer_idx]
        except (AttributeError, IndexError):
            continue
        mlp = getattr(decoder, 'mlp', None)
        if mlp is None:
            continue
        experts = getattr(mlp, 'experts', None)
        if experts is None or isinstance(experts, Qwen3MoeExpertsMLP):
            continue
        if not (hasattr(experts, 'gate_up_proj') and hasattr(experts, 'down_proj')):
            continue
        mlp.experts = convert_qwen3_moe_experts_to_mlp(experts, config)
        converted += 1
    if converted:
        logger.info("Converted %d MoE expert blocks from fused 3D Parameter to nn.Linear ModuleList.", converted)
