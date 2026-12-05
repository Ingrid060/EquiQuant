# -*- coding: utf-8 -*-
"""src/aqt/launch.py 的单元测试：AQT 子进程入口。

main() 固定从 sys.argv 取参数，这里替换 sys.argv 并在临时目录里准备好
模型 config.json 与敏感度分数文件。
"""
import json
import sys

import pytest

from src.aqt import launch

SCORES = {
    "model.layers.0.self_attn.qkv_proj": {"score4": 0.1, "score8": 0.5},
    "model.layers.0.self_attn.o_proj": {"score4": 0.9, "score8": 0.5},
    "lm_head": {"score4": 0.0, "score8": 0.0},
}


def run_launch(tmp_path, monkeypatch, scores=SCORES, model_config=None, extra_args=()):
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    with open(model_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(model_config if model_config is not None else {"num_hidden_layers": 4, "num_experts": 8}, f)

    scores_path = tmp_path / "sensitivity_scores.json"
    with open(scores_path, "w", encoding="utf-8") as f:
        json.dump(scores, f)
    schema_path = tmp_path / "schema.json"
    schema_re_path = tmp_path / "schema_re.json"
    monkeypatch.setattr(sys, "argv", [
        "launch.py",
        "--model-name-or-path", str(model_dir),
        "--hybrid-quant-schema-path", str(schema_path),
        "--hybrid-quant-schema-re-path", str(schema_re_path),
        "--sensitivity-scores-save-path", str(scores_path),
        *extra_args,
    ])

    launch.main()

    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)
    with open(schema_re_path, "r", encoding="utf-8") as f:
        schema_re = json.load(f)
    return schema, schema_re


class TestLaunchMain:
    def test_schema_is_written_from_the_sensitivity_scores(self, tmp_path, monkeypatch):
        schema, schema_re = run_launch(tmp_path, monkeypatch)

        # qkv_proj 的 score4 < score8 → w4a8_dynamic；o_proj → w8a8_default；lm_head 不进入 schema
        assert schema == {
            "w4a8_dynamic": {"include": [
                "*model.layers.*.self_attn.k_proj*",    # 模式按字典序输出：k < q < v
                "*model.layers.*.self_attn.q_proj*",
                "*model.layers.*.self_attn.v_proj*",
            ], "exclude": []},
            "w8a8_default": {"include": ["*model.layers.*.self_attn.o_proj*"], "exclude": []},
        }
        assert set(schema_re) == {"w4a8_dynamic", "w8a8_default"}
        assert schema_re["w8a8_default"] == ["re:.*model.layers.(0).self_attn.o_proj.*"]

    @pytest.mark.parametrize(("model_config", "expected"), [
        # VLM checkpoint 的 config.json 把文本模型的参数放在 text_config 下
        ({"text_config": {"num_hidden_layers": 2, "n_routed_experts": 4}}, (4, 2)),
        ({"num_hidden_layers": 2, "num_experts": 4}, (4, 2)),
        ({}, (0, None)),
    ])
    def test_model_shape_is_read_from_the_model_config(self, tmp_path, monkeypatch, model_config, expected):
        created = []

        class RecordingManager(launch.QuantLayerConfigManager):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                created.append((kwargs["num_experts"], kwargs["num_layers"]))

        monkeypatch.setattr(launch, "QuantLayerConfigManager", RecordingManager)

        run_launch(tmp_path, monkeypatch, model_config=model_config)

        assert created == [expected]

    def test_multimodal_schema_uses_the_language_model_prefix(self, tmp_path, monkeypatch):
        schema, schema_re = run_launch(tmp_path, monkeypatch, extra_args=("--is-mm",))

        assert schema["w4a8_dynamic"]["include"][1] == "*model.language_model.layers.*.self_attn.q_proj*"
        assert schema_re["w4a8_dynamic"][1] == "re:.*model.language_model.layers.(0).self_attn.q_proj.*"

    def test_layer_configs_state_is_loaded_and_saved(self, tmp_path, monkeypatch):
        state_path = tmp_path / "layer_configs.json"
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({"model.layers.0.self_attn.o_proj": {"weight_bits": 8, "act_scope": "per_token"}}, f)

        schema, _ = run_launch(tmp_path, monkeypatch, extra_args=("--layer-configs-path", str(state_path)))

        # 已有状态（w8a8_dynamic）优先于敏感度启发式（w8a8_default）
        assert set(schema) == {"w4a8_dynamic", "w8a8_dynamic"}
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        assert state == {
            "model.layers.0.self_attn.qkv_proj": {"weight_bits": 4, "act_scope": "per_token"},
            "model.layers.0.self_attn.o_proj": {"weight_bits": 8, "act_scope": "per_token"},
            "lm_head": {"weight_bits": 16, "act_scope": "per_token"},
        }

    def test_state_is_not_written_without_the_layer_configs_argument(self, tmp_path, monkeypatch):
        run_launch(tmp_path, monkeypatch)

        assert not (tmp_path / "layer_configs.json").exists()

    def test_missing_state_file_is_tolerated(self, tmp_path, monkeypatch):
        state_path = tmp_path / "not_created_yet.json"

        schema, _ = run_launch(tmp_path, monkeypatch, extra_args=("--layer-configs-path", str(state_path)))

        assert set(schema) == {"w4a8_dynamic", "w8a8_default"}
        with open(state_path, "r", encoding="utf-8") as f:
            assert json.load(f)["lm_head"] == {"weight_bits": 16, "act_scope": "per_token"}

    def test_initial_config_rules_are_applied(self, tmp_path, monkeypatch):
        rules_path = tmp_path / "initial_configs_rules.json"
        with open(rules_path, "w", encoding="utf-8") as f:
            json.dump([{"regex": ".*o_proj", "config": "float"}], f)

        schema, _ = run_launch(tmp_path, monkeypatch, extra_args=("--initial-configs-rules-path", str(rules_path)))

        assert set(schema) == {"w4a8_dynamic"}     # float 不进入 schema

    def test_missing_required_argument_exits(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["launch.py"])

        with pytest.raises(SystemExit) as exc_info:
            launch.main()

        assert exc_info.value.code == 2

    def test_missing_model_config_raises(self, tmp_path, monkeypatch):
        scores_path = tmp_path / "scores.json"
        scores_path.write_text("{}", encoding="utf-8")
        monkeypatch.setattr(sys, "argv", [
            "launch.py",
            "--model-name-or-path", str(tmp_path / "no_such_model"),
            "--hybrid-quant-schema-path", str(tmp_path / "schema.json"),
            "--hybrid-quant-schema-re-path", str(tmp_path / "schema_re.json"),
            "--sensitivity-scores-save-path", str(scores_path),
        ])

        with pytest.raises(FileNotFoundError):
            launch.main()
