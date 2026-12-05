# -*- coding: utf-8 -*-
"""src/aqt/utils/quant_config_manager.py 的单元测试：层量化配置的优先级与 schema 压缩。"""
import json

import pytest

from src.aqt.utils import quant_config_manager as qcm
from src.aqt.utils.quant_config_manager import (
    QuantLayerConfig,
    QuantLayerConfigManager,
    _get_re_format,
    _sort_mapping,
    compress_hybrid_quant_schema,
)


SCORES = {
    "model.layers.0.self_attn.qkv_proj": {"score4": 0.1, "score8": 0.5},
    "model.layers.0.self_attn.o_proj": {"score4": 0.9, "score8": 0.5},
    "model.layers.0.mlp.gate_up_proj": {"score4": 0.5, "score8": 0.5},
    "model.layers.0.mlp.down_proj": {"score4": 0.2, "score8": 0.2},
    "lm_head": {"score4": 0.0, "score8": 0.0},
}


def make_manager(layer_configs=None, rules=None, scores=SCORES, num_experts=None, num_layers=1):
    return QuantLayerConfigManager(
        num_experts=num_experts,
        num_layers=num_layers,
        sensitivity_scores=scores,
        layer_configs=layer_configs,
        initial_configs_rules=rules,
    )


RULE_CONFIGS = {
    "w4a8_dynamic": (4, 8, 0, "per_token"),
    "w8a8_dynamic": (8, 8, 0, "per_token"),
    "w8a8_default": (8, 8, 0, "per_tensor"),
    "w8a8_mxfp8": (8, 8, 0, "mxfp8"),
    "w4a4_mxfp4": (4, 4, 0, "mxfp4"),
    "float": (16, 16, 0, "per_token"),
}


class TestQuantLayerConfig:
    def test_defaults(self):
        config = QuantLayerConfig(weight_bits=8, act_bits=8, group_size=0)

        assert config.act_scope == "per_token"


class TestDetermineLayerConfig:
    def test_skip_layers_are_always_float(self):
        # skips 按子串匹配；即使已有状态（weight_bits=4）也强制 float
        skip_names = (
            "lm_head", "model.embed_tokens", "model.norm", "model.layers.0.mlp.gate.",
            "model.layers.0.mlp.shared_expert_gate", "model.layers.0.self_attn.indexer",
        )
        manager = make_manager(
            scores={name: {"score4": 0.0, "score8": 1.0} for name in skip_names},
            layer_configs={name: {"weight_bits": 4, "act_scope": "per_token"} for name in skip_names},
        )

        for name, cfg in manager.cfg.items():
            assert (cfg.weight_bits, cfg.act_bits, cfg.group_size, cfg.act_scope) == (16, 16, 0, "per_token"), name

    def test_existing_state_wins_over_rules_and_heuristic(self):
        manager = make_manager(
            layer_configs={
                "model.layers.0.self_attn.qkv_proj": {"weight_bits": 8, "act_scope": "per_tensor"},
                "model.layers.0.self_attn.o_proj": {"weight_bits": 4, "act_scope": "per_token"},
            },
            rules=[{"regex": ".*", "config": "float"}],
        )

        assert manager.cfg["model.layers.0.self_attn.qkv_proj"] == QuantLayerConfig(8, 8, 0, "per_tensor")
        assert manager.cfg["model.layers.0.self_attn.o_proj"] == QuantLayerConfig(4, 8, 0, "per_token")

    @pytest.mark.parametrize(("weight_bits", "act_bits"), [(4, 8), (8, 8), (16, 16), (32, 16)])
    def test_activation_bits_follow_the_state_weight_bits(self, weight_bits, act_bits):
        manager = make_manager(layer_configs={
            "model.layers.0.mlp.down_proj": {"weight_bits": weight_bits, "act_scope": "per_token"},
        })

        assert manager.cfg["model.layers.0.mlp.down_proj"].act_bits == act_bits

    @pytest.mark.parametrize(("config_name", "expected"), sorted(RULE_CONFIGS.items()))
    def test_initial_config_rules(self, config_name, expected):
        manager = make_manager(rules=[{"regex": ".*o_proj", "config": config_name}])

        cfg = manager.cfg["model.layers.0.self_attn.o_proj"]
        assert (cfg.weight_bits, cfg.act_bits, cfg.group_size, cfg.act_scope) == expected

    def test_rules_win_over_the_sensitivity_heuristic(self):
        # o_proj 的 score4 >= score8，按启发式应为 w8a8_default；规则优先
        manager = make_manager(rules=[{"regex": r"model\.layers\.0\.self_attn\.o_proj", "config": "w4a8_dynamic"}])

        assert manager.cfg["model.layers.0.self_attn.o_proj"].weight_bits == 4

    def test_first_matching_rule_wins(self):
        manager = make_manager(rules=[
            {"regex": ".*o_proj", "config": "float"},
            {"regex": ".*", "config": "w4a8_dynamic"},
        ])

        assert manager.cfg["model.layers.0.self_attn.o_proj"].weight_bits == 16
        assert manager.cfg["model.layers.0.mlp.down_proj"].weight_bits == 4

    def test_rule_regex_is_anchored_at_the_start(self):
        # re.match 只从开头匹配："layers\.0\." 匹配不上 "model.layers.0...."，规则不生效，走启发式（w4a8_dynamic）
        manager = make_manager(rules=[{"regex": r"layers\.0\.", "config": "float"}])
        assert manager.cfg["model.layers.0.self_attn.qkv_proj"].weight_bits == 4

        manager = make_manager(rules=[{"regex": r".*layers\.0\.", "config": "float"}])
        assert manager.cfg["model.layers.0.self_attn.qkv_proj"].weight_bits == 16

    def test_unknown_rule_config_is_ignored(self):
        manager = make_manager(rules=[{"regex": ".*", "config": "int2"}])

        assert all(cfg.weight_bits != 2 for cfg in manager.cfg.values())

    def test_rule_without_regex_is_ignored(self):
        manager = make_manager(rules=[{"config": "float"}])

        assert manager.cfg["model.layers.0.self_attn.qkv_proj"].weight_bits == 4

    def test_sensitivity_heuristic(self):
        manager = make_manager()

        # score4 < score8：4-bit 损伤可接受 → w4a8_dynamic；否则 → w8a8_default
        assert manager.cfg["model.layers.0.self_attn.qkv_proj"] == QuantLayerConfig(4, 8, 0, "per_token")
        assert manager.cfg["model.layers.0.self_attn.o_proj"] == QuantLayerConfig(8, 8, 0, "per_tensor")
        assert manager.cfg["model.layers.0.mlp.gate_up_proj"] == QuantLayerConfig(8, 8, 0, "per_tensor")
        assert manager.cfg["model.layers.0.mlp.down_proj"] == QuantLayerConfig(8, 8, 0, "per_tensor")

    def test_layers_without_scores_fall_back_to_w8a8_dynamic(self):
        manager = make_manager()

        cfg = manager._determine_layer_config("model.layers.0.linear_attn.out_proj")

        assert cfg == QuantLayerConfig(8, 8, 0, "per_token")

    def test_sensitivity_scores_are_required(self):
        with pytest.raises(AttributeError):
            QuantLayerConfigManager(num_experts=0, num_layers=1, sensitivity_scores=None)

    def test_every_layer_in_the_scores_gets_a_config(self):
        manager = make_manager()

        assert set(manager.cfg) == set(SCORES)
        assert manager.num_experts is None
        assert manager.num_layers == 1


class TestCreateQuantLayersMapping:
    def test_format_names(self):
        layer = "model.layers.0.self_attn.o_proj"
        for weight_bits, act_scope, expected in [
            (16, "per_token", "float"),
            (8, "per_token", "w8a8_dynamic"),
            (8, "per_tensor", "w8a8_default"),
            (8, "mxfp8", "w8a8_mxfp8"),
            (4, "per_token", "w4a8_dynamic"),
            (4, "mxfp4", "w4a4_mxfp4"),
        ]:
            manager = make_manager(layer_configs={layer: {"weight_bits": weight_bits, "act_scope": act_scope}})

            assert manager.create_quant_layers_mapping()[layer] == expected

    def test_unsupported_weight_bits_raise(self):
        manager = make_manager()
        manager.cfg["model.layers.0.self_attn.o_proj"] = QuantLayerConfig(weight_bits=2, act_bits=8, group_size=0)

        with pytest.raises(NotImplementedError):
            manager.create_quant_layers_mapping()

    def test_lm_head_is_float(self):
        assert make_manager().create_quant_layers_mapping()["lm_head"] == "float"


class TestGetReFormat:
    def test_empty_input(self):
        assert _get_re_format([]) == []

    def test_names_without_a_layer_index(self):
        assert _get_re_format(["lm_head", "model.norm"]) == []

    def test_layer_indices_are_merged_into_one_alternation(self):
        assert _get_re_format([
            "model.layers.1.self_attn.o_proj",
            "model.layers.0.self_attn.o_proj",
        ]) == ["re:.*model.layers.(1|0).self_attn.o_proj.*"]

    def test_names_without_an_index_are_skipped(self):
        assert _get_re_format(["model.layers.0.self_attn.o_proj", "lm_head"]) == [
            "re:.*model.layers.(0).self_attn.o_proj.*"
        ]

    def test_expert_groups_are_expanded_to_the_three_projections(self):
        results = _get_re_format(["model.language_model.layers.0.mlp.experts.7.gate_proj"])

        assert len(results) == 3
        assert results[0] == "re:.*model.language_model.layers.(0).mlp.experts.7.gate_proj.*.gate_proj.*"
        assert [result[len("re:.*model.language_model.layers.(0).mlp.experts.7.gate_proj.*"):] for result in results] == [
            ".gate_proj.*", ".up_proj.*", ".down_proj.*",
        ]


class TestSortMapping:
    def test_output_order_is_canonical(self):
        mapping = {
            "p_b": {"w8a8_dynamic": ["z", "a"], "w4a8_dynamic": ["m"]},
            "p_a": {"float": ["y", "x"]},
        }

        assert list(_sort_mapping(mapping)) == ["p_a", "p_b"]
        assert list(_sort_mapping(mapping)["p_b"]) == ["w4a8_dynamic", "w8a8_dynamic"]   # 先按列表长度，再按方案名
        assert _sort_mapping(mapping)["p_b"]["w8a8_dynamic"] == ["a", "z"]
        assert _sort_mapping(mapping)["p_a"]["float"] == ["x", "y"]

    def test_input_is_not_mutated(self):
        mapping = {"p": {"w8a8_dynamic": ["z", "a"]}}

        _sort_mapping(mapping)

        assert mapping == {"p": {"w8a8_dynamic": ["z", "a"]}}


class TestCompressHybridQuantSchema:
    CFG = {
        "model.layers.0.self_attn.qkv_proj": "w4a8_dynamic",
        "model.layers.1.self_attn.qkv_proj": "w4a8_dynamic",
        "model.layers.0.self_attn.o_proj": "w8a8_dynamic",
        "model.layers.1.self_attn.o_proj": "w4a8_dynamic",
        "model.layers.0.mlp.gate_up_proj": "w8a8_dynamic",
        "model.layers.1.mlp.gate_up_proj": "w8a8_dynamic",
        "model.layers.0.mlp.down_proj": "float",
        "model.layers.1.mlp.down_proj": "w4a8_dynamic",
        "lm_head": "float",
    }

    def test_single_schema_patterns_are_included_wholesale(self):
        output, _ = compress_hybrid_quant_schema({"model.layers.0.self_attn.qkv_proj": "w4a8_dynamic"})

        assert output == {"w4a8_dynamic": {"include": [
            "*model.layers.*.self_attn.k_proj*",    # 模式按字典序输出：k < q < v
            "*model.layers.*.self_attn.q_proj*",
            "*model.layers.*.self_attn.v_proj*",
        ], "exclude": []}}

    def test_full_expected_output(self):
        # 同一模式下各层方案不一致时（o_proj / down_proj）：按方案名排序，排在前面的方案逐层列入 include，
        # 同时从最后一个方案的 include 中排除；最后一个方案则直接包含整个模式
        output, output_re = compress_hybrid_quant_schema(self.CFG)

        assert output == {
            "w4a8_dynamic": {
                "include": [
                    "*model.layers.*.mlp.down_proj*",
                    "*model.layers.*.self_attn.k_proj*",
                    "*model.layers.1.self_attn.o_proj*",
                    "*model.layers.*.self_attn.q_proj*",
                    "*model.layers.*.self_attn.v_proj*",
                ],
                "exclude": ["*model.layers.0.mlp.down_proj*"],     # 该层是 float
            },
            "w8a8_dynamic": {
                "include": [
                    "*model.layers.*.mlp.gate_proj*",
                    "*model.layers.*.mlp.up_proj*",
                    "*model.layers.*.self_attn.o_proj*",
                ],
                "exclude": ["*model.layers.1.self_attn.o_proj*"],
            },
        }
        assert output_re == {
            "w4a8_dynamic": [
                "re:.*model.layers.(1).mlp.down_proj.*",
                "re:.*model.layers.(0|1).self_attn.k_proj.*",
                "re:.*model.layers.(1).self_attn.o_proj.*",
                "re:.*model.layers.(0|1).self_attn.q_proj.*",
                "re:.*model.layers.(0|1).self_attn.v_proj.*",
            ],
            "w8a8_dynamic": [
                "re:.*model.layers.(0|1).mlp.gate_proj.*",
                "re:.*model.layers.(0|1).mlp.up_proj.*",
                "re:.*model.layers.(0).self_attn.o_proj.*",
            ],
        }

    def test_float_is_removed_from_the_output(self):
        output, output_re = compress_hybrid_quant_schema(self.CFG)

        assert "float" not in output
        assert "float" not in output_re

    def test_output_is_independent_of_input_order(self):
        reversed_cfg = dict(reversed(list(self.CFG.items())))

        forward = compress_hybrid_quant_schema(self.CFG)
        backward = compress_hybrid_quant_schema(reversed_cfg)

        assert json.dumps(forward) == json.dumps(backward)

    def test_layers_without_subsets_are_skipped(self):
        # 跳过的层不进入 include；但 schema 的键集合来自 cfg 的方案取值（float 会被删除）
        output, output_re = compress_hybrid_quant_schema({
            "lm_head": "float",
            "model.embed_tokens": "float",
            "model.norm": "float",
            # 单个 q_proj 不是分组名，无法展开
            "model.layers.0.self_attn.q_proj": "w4a8_dynamic",
        })

        assert (output, output_re) == ({"w4a8_dynamic": {"include": [], "exclude": []}}, {"w4a8_dynamic": []})

    def test_non_transformer_layers_raise(self):
        with pytest.raises(ValueError, match="not found in any pattern"):
            compress_hybrid_quant_schema({"visual.blocks.0.self_attn.qkv_proj": "w4a8_dynamic"})

    def test_multimodal_output_uses_the_language_model_prefix(self):
        output, output_re = compress_hybrid_quant_schema(
            {"model.layers.0.self_attn.qkv_proj": "w4a8_dynamic", "model.layers.0.mlp.experts": "w4a8_dynamic"},
            is_mm=True,
        )

        assert sorted(output["w4a8_dynamic"]["include"]) == [
            "*model.language_model.layers.*.mlp.experts*",
            "*model.language_model.layers.*.self_attn.k_proj*",
            "*model.language_model.layers.*.self_attn.q_proj*",
            "*model.language_model.layers.*.self_attn.v_proj*",
        ]
        assert sorted(output_re["w4a8_dynamic"]) == [
            "re:.*model.language_model.layers.(0).mlp.experts.*.down_proj.*",
            "re:.*model.language_model.layers.(0).mlp.experts.*.gate_proj.*",
            "re:.*model.language_model.layers.(0).mlp.experts.*.up_proj.*",
            "re:.*model.language_model.layers.(0).self_attn.k_proj.*",
            "re:.*model.language_model.layers.(0).self_attn.q_proj.*",
            "re:.*model.language_model.layers.(0).self_attn.v_proj.*",
        ]

    def test_expert_group_is_compressed_to_one_pattern(self):
        output, output_re = compress_hybrid_quant_schema({"model.layers.0.mlp.experts": "w8a8_dynamic"})

        assert output == {"w8a8_dynamic": {"include": ["*model.layers.*.mlp.experts*"], "exclude": []}}
        assert output_re == {"w8a8_dynamic": [
            "re:.*model.layers.(0).mlp.experts.*.gate_proj.*",
            "re:.*model.layers.(0).mlp.experts.*.up_proj.*",
            "re:.*model.layers.(0).mlp.experts.*.down_proj.*",
        ]}

    def test_pattern_table_ends_with_a_catch_all(self):
        assert qcm.TRANSFORMER_LAYER_PATTERNS[-1] == "*"
        assert len(set(qcm.TRANSFORMER_LAYER_PATTERNS)) == len(qcm.TRANSFORMER_LAYER_PATTERNS)
