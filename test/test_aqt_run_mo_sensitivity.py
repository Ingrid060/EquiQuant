# -*- coding: utf-8 -*-
"""src/aqt/run_mo_sensitivity.py 的单元测试：MO 敏感度分析子进程入口的参数交接与结果回传。

真正的分析（run_mo_sensitivity_analysis）需要 NPU 与 Model Optimizer，这里替换成记录参数的假函数。
"""
import json
import sys

import pytest

import src.aqt.mo_sensitivity as mo_sensitivity_module
from src.aqt import run_mo_sensitivity


@pytest.fixture
def analysis(monkeypatch):
    """替换 run_mo_sensitivity_analysis，记录调用参数；返回值由用例通过 return_value 设置。"""
    calls = []
    state = {"return_value": {"sensitivity_scores": {}}}

    def fake_analysis(**kwargs):
        calls.append(kwargs)
        return state["return_value"]

    monkeypatch.setattr(mo_sensitivity_module, "run_mo_sensitivity_analysis", fake_analysis)
    state["calls"] = calls
    return state


def build_argv(tmp_path, extra_args=(), write_disabled=True):
    mo_config = tmp_path / "mo_config.json"
    mo_config.write_text(json.dumps({"mo_effective_bits": 6.0, "mo_method": "aumann_shapley"}), encoding="utf-8")
    disabled_json = tmp_path / "disabled_layers.json"
    if write_disabled:
        disabled_json.write_text(json.dumps(["lm_head"]), encoding="utf-8")
    return [
        "run_mo_sensitivity.py",
        "--model-path", "/models/qwen",
        "--calib-data-path", "/data/calib.jsonl",
        "--save-dir", str(tmp_path / "save"),
        "--sensitivity-scores-save-path", str(tmp_path / "scores.json"),
        "--mo-config-json", str(mo_config),
        "--disabled-layers-json", str(disabled_json),
        "--result-json", str(tmp_path / "result.json"),
        *extra_args,
    ]


def run_main(tmp_path, monkeypatch, analysis, extra_args=(), write_disabled=True):
    monkeypatch.setattr(sys, "argv", build_argv(tmp_path, extra_args, write_disabled))

    run_mo_sensitivity.main()

    with open(tmp_path / "result.json", "r", encoding="utf-8") as f:
        return json.load(f)


class TestMain:
    def test_arguments_are_forwarded_to_the_analysis(self, tmp_path, monkeypatch, analysis):
        summary = run_main(tmp_path, monkeypatch, analysis)

        assert analysis["calls"] == [{
            "model_path": "/models/qwen",
            "calib_data_path": "/data/calib.jsonl",
            "save_dir": str(tmp_path / "save"),
            "sensitivity_scores_save_path": str(tmp_path / "scores.json"),
            "mo_config": {"mo_effective_bits": 6.0, "mo_method": "aumann_shapley"},
            "disabled_layers": ["lm_head"],
            "reuse_damage_model": False,
        }]
        assert summary == {
            "status": "ok",
            "save_dir": str(tmp_path / "save"),
            "sensitivity_scores_save_path": str(tmp_path / "scores.json"),
            "hybrid_quant_schema_path": str(tmp_path / "save" / "mo_hybrid_quant_schema.json"),
            "layer_configs_path": str(tmp_path / "save" / "mo_layer_configs.json"),
            "state_dict_path": str(tmp_path / "save" / "mo_state_dict.json"),
        }

    def test_reuse_damage_model_flag(self, tmp_path, monkeypatch, analysis):
        run_main(tmp_path, monkeypatch, analysis, extra_args=("--reuse-damage-model",))

        assert analysis["calls"][0]["reuse_damage_model"] is True

    def test_missing_disabled_layers_file_passes_none(self, tmp_path, monkeypatch, analysis):
        run_main(tmp_path, monkeypatch, analysis, write_disabled=False)

        assert analysis["calls"][0]["disabled_layers"] is None

    def test_failed_analysis_writes_a_failed_marker_and_exits(self, tmp_path, monkeypatch, analysis, capsys):
        analysis["return_value"] = None

        with pytest.raises(SystemExit) as exc_info:
            run_main(tmp_path, monkeypatch, analysis)

        assert exc_info.value.code == 1
        with open(tmp_path / "result.json", "r", encoding="utf-8") as f:
            assert json.load(f) == {"status": "failed"}
        assert "returned None" in capsys.readouterr().err

    @pytest.mark.parametrize("missing", ["--model-path", "--mo-config-json", "--result-json"])
    def test_required_arguments(self, tmp_path, monkeypatch, analysis, missing):
        argv = build_argv(tmp_path)
        index = argv.index(missing)
        del argv[index:index + 2]          # 连同它的值一起删掉
        monkeypatch.setattr(sys, "argv", argv)

        with pytest.raises(SystemExit) as exc_info:
            run_mo_sensitivity.main()

        assert exc_info.value.code == 2
        assert analysis["calls"] == []
