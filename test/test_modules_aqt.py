# -*- coding: utf-8 -*-
"""src/modules/aqt.py 的单元测试：AutomaticQuantizationTool。

AQT 的 launch / 敏感度分析都在子进程里执行，这里把 ShellRunner.run_cmd 替换成假实现，
只验证优先队列、逐层升级、命令行拼装以及 MO 子进程结果的交接。
"""
import json
import os
import re

import pytest

from src.modules.aqt import SUPPORTED_SENSITIVITY_METHODS, AutomaticQuantizationTool
from src.utils import paths
from src.utils.shell import ShellRunner


SCORES = {
    "model.layers.0.self_attn.o_proj": {"score4": 0.9, "score8": 0.1},
    "model.layers.1.self_attn.o_proj": {"score4": 0.5, "score8": 0.4},
    "model.layers.0.mlp.down_proj": {"score4": 0.3, "score8": 0.2},
    "lm_head": {"score4": 0.1, "score8": 0.05},
}
DEFAULT_PATH = ["w4a8_dynamic", "w8a8_default", "w8a8_dynamic", "w8a8_mxfp8", "w4a4_mxfp4", "float"]


def make_tool(tmp_path, monkeypatch, config=None, tuning_strategy=None, **kwargs):
    config = {"sensitivity_method": "mse", "quant_data_path": "/data/calib.jsonl", **(config or {})}
    return AutomaticQuantizationTool(
        config,
        tuning_strategy,
        str(tmp_path / "model"),
        {"base_dir": str(tmp_path)},
        **kwargs,
    )


def write_scores(tool, scores=SCORES):
    os.makedirs(os.path.dirname(tool.sensitivity_scores_save_path), exist_ok=True)
    with open(tool.sensitivity_scores_save_path, "w", encoding="utf-8") as f:
        json.dump(scores, f)


def write_layer_configs(tool, state):
    with open(tool.layer_configs_path, "w", encoding="utf-8") as f:
        json.dump(state, f)


def read_layer_configs(tool):
    with open(tool.layer_configs_path, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def run_cmd(monkeypatch):
    """替换 ShellRunner.run_cmd，记录命令并按需由用例的 on_call 产出文件。"""
    calls = []
    state = {"on_call": None, "result": (True, "stdout\n", "")}

    def fake_run_cmd(cmd, timeout=None, log_path=None, cwd=None):
        calls.append({"cmd": cmd, "timeout": timeout, "log_path": log_path, "cwd": cwd})
        if state["on_call"]:
            state["on_call"](cmd, len(calls))
        return state["result"]

    monkeypatch.setattr(ShellRunner, "run_cmd", staticmethod(fake_run_cmd))
    state["calls"] = calls
    return state


def _arg(cmd, flag):
    match = re.search(re.escape(flag) + r"\s+(\S+)", cmd)
    return match.group(1).strip("'\"") if match else None


class TestInit:
    def test_paths_are_derived_from_the_workspace(self, tmp_path, monkeypatch):
        tool = make_tool(tmp_path, monkeypatch)
        results = str(tmp_path / "aqt_results")

        assert tool.results_root == results
        assert tool.layer_configs_path == os.path.join(results, "layer_configs.json")
        assert tool.initial_configs_rules_path == os.path.join(results, "initial_configs_rules.json")
        assert tool.sensitivity_scores_save_path == os.path.join(
            results, "minmax", "sensitivity_scores.json"
        )
        assert tool.mo_hybrid_quant_schema_path == os.path.join(
            results, "minmax", "mo_hybrid_quant_schema.json"
        )
        assert tool.mo_layer_configs_path == os.path.join(
            results, "minmax", "mo_layer_configs.json"
        )
        assert tool.priority_queue == []
        assert os.path.isdir(results)

    def test_quant_type_selects_the_sub_directory(self, tmp_path, monkeypatch):
        tool = make_tool(tmp_path, monkeypatch, quant_type="ssz")

        assert os.path.join("ssz", "sensitivity_scores.json") in tool.sensitivity_scores_save_path

    def test_defaults_and_configured_values(self, tmp_path, monkeypatch):
        default_tool = make_tool(tmp_path, monkeypatch)
        tool = make_tool(tmp_path, monkeypatch, {
            "sensitivity_metric": "kl_div",
            "omp_num_threads": 8,
            "ascend_visible_devices": "6,7",
        })

        assert default_tool.metric == "mse"
        assert default_tool.sensitivity_method == "mse"
        assert default_tool.omp_num_threads == 32
        assert default_tool.visible_devices == "0"
        assert (tool.metric, tool.omp_num_threads, tool.visible_devices) == ("kl_div", 8, "6,7")

    def test_none_config_and_strategy_are_tolerated(self, tmp_path, monkeypatch):
        tool = AutomaticQuantizationTool(None, None, str(tmp_path), {"base_dir": str(tmp_path)})

        assert tool.config == {}
        assert tool.tuning_strategy == {}
        with open(tool.initial_configs_rules_path, "r", encoding="utf-8") as f:
            assert json.load(f) == []

    def test_unsupported_sensitivity_method_raises(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="sensitivity_method"):
            make_tool(tmp_path, monkeypatch, {"sensitivity_method": "hessian"})

    def test_supported_methods(self):
        assert SUPPORTED_SENSITIVITY_METHODS == ["mse", "aumann_shapley"]

    def test_results_dir_environment_variable_wins(self, tmp_path, monkeypatch):
        env_dir = str(tmp_path / "aqt_from_env")
        monkeypatch.setenv(paths.ENV_AQT_RESULTS_DIR, env_dir)

        tool = make_tool(tmp_path, monkeypatch, {"results_dir": str(tmp_path / "ignored")})

        assert tool.results_root == os.path.abspath(env_dir)

    def test_initial_layer_configs_are_saved_for_launch(self, tmp_path, monkeypatch):
        rules = [{"regex": "lm_head", "config": "float"}]

        make_tool(tmp_path, monkeypatch, tuning_strategy={"initial_layer_configs": rules})

        with open(os.path.join(str(tmp_path), "aqt_results", "initial_configs_rules.json"), "r") as f:
            assert json.load(f) == rules


class TestPriorityQueue:
    def test_empty_without_sensitivity_scores(self, tmp_path, monkeypatch, eq_log):
        tool = make_tool(tmp_path, monkeypatch)

        assert tool.get_priority_queue() == []
        assert any("Sensitivity scores not found" in r.getMessage() for r in eq_log.records)

    def test_one_upgrade_per_transition_in_the_default_path(self, tmp_path, monkeypatch):
        tool = make_tool(tmp_path, monkeypatch)
        write_scores(tool)

        queue = tool.get_priority_queue()
        assert len(queue) == len(SCORES) * (len(DEFAULT_PATH) - 1)
        # 每层按默认路径依次生成 5 个升级步骤
        o_proj = [u for u in queue if u["layer"] == "model.layers.0.self_attn.o_proj"]
        assert [(u["source"], u["target"]) for u in o_proj] == list(zip(DEFAULT_PATH, DEFAULT_PATH[1:]))
        assert [u["phase"] for u in o_proj] == [1, 2, 3, 4, 5]

    def test_transition_value_is_the_metric_reduction(self, tmp_path, monkeypatch):
        tool = make_tool(tmp_path, monkeypatch)
        write_scores(tool)
        by_key = {(u["layer"], u["target"]): u for u in tool.get_priority_queue()}
        o_proj = "model.layers.0.self_attn.o_proj"

        assert by_key[(o_proj, "w8a8_default")]["val"] == pytest.approx(0.8)
        assert by_key[(o_proj, "w8a8_default")]["phase"] == 1
        # w8a8_default → w8a8_dynamic：权重位数不变，按 8-bit 敏感度排序
        assert by_key[(o_proj, "w8a8_dynamic")]["val"] == pytest.approx(0.1)
        assert by_key[(o_proj, "w8a8_dynamic")]["phase"] == 2
        assert by_key[(o_proj, "w8a8_mxfp8")]["val"] == pytest.approx(0.1)
        # → w4a4_mxfp4：按 4-bit 敏感度排序
        assert by_key[(o_proj, "w4a4_mxfp4")]["val"] == pytest.approx(0.9)
        assert by_key[(o_proj, "float")]["val"] == 0.0
        assert by_key[(o_proj, "float")]["phase"] == 5

    def test_queue_is_sorted_by_phase_then_descending_value(self, tmp_path, monkeypatch):
        tool = make_tool(tmp_path, monkeypatch)
        write_scores(tool)

        queue = tool.get_priority_queue()
        keys = [(u["phase"], u["val"]) for u in queue]

        assert keys == sorted(keys, key=lambda k: (k[0], -k[1]))
        assert [u["layer"] for u in queue[:4]] == [
            "model.layers.0.self_attn.o_proj",
            "model.layers.1.self_attn.o_proj",
            "model.layers.0.mlp.down_proj",
            "lm_head",
        ]

    def test_queue_is_cached(self, tmp_path, monkeypatch):
        tool = make_tool(tmp_path, monkeypatch)
        write_scores(tool)

        assert tool.get_priority_queue() is tool.get_priority_queue()

    def test_upgrade_scheme_overrides_the_path_for_matching_layers(self, tmp_path, monkeypatch):
        tool = make_tool(tmp_path, monkeypatch, tuning_strategy={
            "upgrade_schemes": [{"regex": ".*down_proj", "path": ["w4a8_dynamic", "float"]}]
        })
        write_scores(tool)

        queue = tool.get_priority_queue()
        down_proj = [u for u in queue if u["layer"] == "model.layers.0.mlp.down_proj"]

        # 自定义路径只有一个过渡 w4a8_dynamic → float，优先级取 4-bit 的敏感度
        assert [(u["source"], u["target"], u["val"]) for u in down_proj] == [("w4a8_dynamic", "float", 0.3)]

    def test_calculate_transition_value_special_cases(self, tmp_path, monkeypatch):
        tool = make_tool(tmp_path, monkeypatch)
        data = {"score4": 0.4, "score8": 0.3}

        assert tool._calculate_transition_value(data, "w4a8_dynamic", "float") == 0.4
        assert tool._calculate_transition_value(data, "w8a8_default", "w8a8_mxfp8") == 0.3
        # 4-bit 比 8-bit 更不敏感时差值不取负
        assert tool._calculate_transition_value({"score4": 0.1, "score8": 0.5}, "w4a8_dynamic", "w8a8_default") == 0

    def test_missing_scores_default_to_zero(self, tmp_path, monkeypatch):
        tool = make_tool(tmp_path, monkeypatch)

        assert tool._calculate_transition_value({}, "w4a8_dynamic", "float") == 0.0


class TestApplyUpgrades:
    STATE = {
        "model.layers.0.self_attn.o_proj": {"weight_bits": 4, "act_scope": "per_token"},
        "model.layers.1.self_attn.o_proj": {"weight_bits": 4, "act_scope": "per_token"},
        "model.layers.0.mlp.down_proj": {"weight_bits": 4, "act_scope": "per_token"},
    }

    def _tool_with_state(self, tmp_path, monkeypatch):
        tool = make_tool(tmp_path, monkeypatch)
        write_scores(tool)
        write_layer_configs(tool, self.STATE)
        return tool

    def test_without_layer_configs_nothing_is_applied(self, tmp_path, monkeypatch, eq_log):
        tool = make_tool(tmp_path, monkeypatch)

        tool.apply_upgrades(3)

        assert not os.path.exists(tool.layer_configs_path)
        assert any("No layer_configs.json found" in r.getMessage() for r in eq_log.records)

    def test_applies_most_sensitive_layers_first_within_the_lowest_phase(self, tmp_path, monkeypatch):
        tool = self._tool_with_state(tmp_path, monkeypatch)

        tool.apply_upgrades(2)

        state = read_layer_configs(tool)
        assert state["model.layers.0.self_attn.o_proj"] == {"weight_bits": 8, "act_scope": "per_tensor"}
        assert state["model.layers.1.self_attn.o_proj"] == {"weight_bits": 8, "act_scope": "per_tensor"}
        assert state["model.layers.0.mlp.down_proj"] == {"weight_bits": 4, "act_scope": "per_token"}

    def test_all_layers_of_the_phase_are_upgraded_when_k_is_large(self, tmp_path, monkeypatch):
        tool = self._tool_with_state(tmp_path, monkeypatch)

        tool.apply_upgrades(100)

        assert all(layer["weight_bits"] == 8 for layer in read_layer_configs(tool).values())

    def test_phases_are_strict(self, tmp_path, monkeypatch):
        tool = self._tool_with_state(tmp_path, monkeypatch)
        tool.apply_upgrades(2)

        # 第 2 次：剩下的 down_proj 还在 Phase 1，已升级的两层不能先进入 Phase 2
        tool.apply_upgrades(10)

        state = read_layer_configs(tool)
        assert state["model.layers.0.mlp.down_proj"]["act_scope"] == "per_tensor"
        assert state["model.layers.0.self_attn.o_proj"]["act_scope"] == "per_tensor"

    def test_second_phase_moves_layers_to_w8a8_dynamic(self, tmp_path, monkeypatch):
        tool = self._tool_with_state(tmp_path, monkeypatch)
        tool.apply_upgrades(10)

        tool.apply_upgrades(10)

        assert all(layer == {"weight_bits": 8, "act_scope": "per_token"}
                   for layer in read_layer_configs(tool).values())

    def test_layers_missing_from_the_state_are_ignored(self, tmp_path, monkeypatch):
        tool = self._tool_with_state(tmp_path, monkeypatch)
        write_layer_configs(tool, {"model.layers.9.self_attn.o_proj": {"weight_bits": 4, "act_scope": "per_token"}})

        tool.apply_upgrades(5)

        assert read_layer_configs(tool) == {
            "model.layers.9.self_attn.o_proj": {"weight_bits": 4, "act_scope": "per_token"}
        }

    def test_every_target_format_is_written_to_the_state(self, tmp_path, monkeypatch):
        targets = {
            "float": (16, "per_token"),
            "w8a8_default": (8, "per_tensor"),
            "w8a8_dynamic": (8, "per_token"),
            "w8a8_mxfp8": (8, "mxfp8"),
            "w4a8_dynamic": (4, "per_token"),
            "w4a4_mxfp4": (4, "mxfp4"),
        }
        for target, (weight_bits, act_scope) in targets.items():
            layer = f"model.layers.0.{target}"
            tool = make_tool(tmp_path, monkeypatch)
            write_scores(tool, {layer: {"score4": 1.0, "score8": 1.0}})
            tool.priority_queue = [{"layer": layer, "source": "w4a8_dynamic", "target": target,
                                    "val": 1.0, "phase": 1}]
            write_layer_configs(tool, {layer: {"weight_bits": 4, "act_scope": "per_token"}})

            tool.apply_upgrades(1)

            assert read_layer_configs(tool)[layer] == {"weight_bits": weight_bits, "act_scope": act_scope}, target


class TestSensitivityAnalysis:
    def test_analysis_can_be_skipped(self, tmp_path, monkeypatch, eq_log):
        tool = make_tool(tmp_path, monkeypatch)
        tool._compute_mse_sensitivity = lambda: pytest.fail("不应执行分析")

        tool.compute_sensitivity_scores_only(flag=False)

        assert any("Sensitivity analysis skipped" in r.getMessage() for r in eq_log.records)

    @pytest.mark.parametrize(("method", "expected_call"), [
        ("mse", "_compute_mse_sensitivity"),
        ("aumann_shapley", "_compute_mo_sensitivity"),
    ])
    def test_analysis_is_dispatched_by_method(self, tmp_path, monkeypatch, method, expected_call):
        tool = make_tool(tmp_path, monkeypatch, {"sensitivity_method": method})
        calls = []
        monkeypatch.setattr(tool, expected_call, lambda *a, **kw: calls.append((a, kw)))
        tool.compute_sensitivity_scores_only()

        assert len(calls) == 1

    def test_mse_command(self, tmp_path, monkeypatch):
        tool = make_tool(tmp_path, monkeypatch, {
            "is_mm": True, "is_deepseek_v32": True, "quant_samples_num": 16, "quant_context_length": 512,
        })
        tool.visible_devices = "6,7"

        cmd = tool._compute_sensitivity_scores_cmd("/save", "/data/calib.jsonl", "/save/calib_data.pt")

        # shlex.quote 只对含特殊字符的值加引号，"6,7" 与 "32" 原样输出
        assert cmd.startswith("export ASCEND_RT_VISIBLE_DEVICES=6,7; export OMP_NUM_THREADS=32; ")
        assert "python -m src.aqt.compute_sensitivity_scores" in cmd
        assert _arg(cmd, "--model-name-or-path") == os.path.abspath(str(tmp_path / "model"))
        assert _arg(cmd, "--quant-data-path") == "/data/calib.jsonl"
        assert _arg(cmd, "--quant-data-save-path") == "/save/calib_data.pt"
        assert _arg(cmd, "--quant-samples-num") == "16"
        assert _arg(cmd, "--quant-context-length") == "512"
        assert _arg(cmd, "--quant-type") == "minmax"
        assert _arg(cmd, "--sensitivity-metric") == "mse"
        assert _arg(cmd, "--save-dir") == "/save"
        assert _arg(cmd, "--sensitivity_scores_save_path") == tool.sensitivity_scores_save_path
        assert cmd.endswith("--is-mm --is-deepseek-v32 ")

    def test_mse_analysis_runs_the_subprocess(self, tmp_path, monkeypatch, run_cmd):
        tool = make_tool(tmp_path, monkeypatch)
        run_cmd["on_call"] = lambda cmd, n: write_scores(tool)

        tool._compute_mse_sensitivity()

        [call] = run_cmd["calls"]
        assert call["timeout"] == 10800
        assert call["log_path"] == os.path.join(str(tmp_path), "aqt_results", "compute_sensitivity_scores.log")
        assert os.path.isdir(os.path.join(str(tmp_path), "aqt_results", "minmax"))

    def test_mse_analysis_without_calibration_data_does_not_run(self, tmp_path, monkeypatch, run_cmd, eq_log):
        tool = make_tool(tmp_path, monkeypatch, {"quant_data_path": ""})

        assert tool._compute_mse_sensitivity() is None

        assert run_cmd["calls"] == []
        assert any("aqt_quant_data_path" in r.getMessage() for r in eq_log.records)

    def test_mse_analysis_failure_is_logged(self, tmp_path, monkeypatch, run_cmd, eq_log):
        tool = make_tool(tmp_path, monkeypatch)
        run_cmd["result"] = (False, "", "")

        tool._compute_mse_sensitivity()

        assert any("Computing sensitivity scores (mse) failed" in r.getMessage() for r in eq_log.records)

    def test_mo_analysis_is_the_full_analysis(self, tmp_path, monkeypatch):
        tool = make_tool(tmp_path, monkeypatch, {"sensitivity_method": "aumann_shapley"})
        calls = []
        monkeypatch.setattr(tool, "_run_mo_analysis", lambda reuse_damage_model: calls.append(reuse_damage_model))

        tool._compute_mo_sensitivity()

        assert calls == [False]


class TestRunMoAnalysis:
    def _tool(self, tmp_path, monkeypatch, **config):
        tool = make_tool(tmp_path, monkeypatch, {
            "sensitivity_method": "aumann_shapley",
            "mo_visible_devices": "6,7",
            "mo_effective_bits": 6.0,
            **config,
        })
        tool.config["disabled_layers"] = ["lm_head"]
        return tool

    def _ok_subprocess(self, tool, status="ok", write_layer_configs=True):
        def on_call(cmd, n):
            result_json = _arg(cmd, "--result-json")
            with open(result_json, "w", encoding="utf-8") as f:
                json.dump({"status": status}, f)
            if write_layer_configs:
                os.makedirs(os.path.dirname(tool.mo_layer_configs_path), exist_ok=True)
                with open(tool.mo_layer_configs_path, "w", encoding="utf-8") as f:
                    f.write('{"layer": {"weight_bits": 8, "act_scope": "per_token"}}')

        return on_call

    def test_subprocess_command_and_handover(self, tmp_path, monkeypatch, run_cmd):
        tool = self._tool(tmp_path, monkeypatch)
        run_cmd["on_call"] = self._ok_subprocess(tool)

        result = tool._run_mo_analysis(reuse_damage_model=False)

        save_dir = os.path.join(str(tmp_path), "aqt_results", "minmax")
        assert result == {"save_dir": save_dir, "sensitivity_scores_save_path": tool.sensitivity_scores_save_path}
        [call] = run_cmd["calls"]
        cmd = call["cmd"]
        assert cmd.startswith("export ASCEND_RT_VISIBLE_DEVICES=6,7; export OMP_NUM_THREADS=32; ")
        assert "python -m src.aqt.run_mo_sensitivity" in cmd
        assert _arg(cmd, "--model-path") == os.path.abspath(str(tmp_path / "model"))
        assert _arg(cmd, "--calib-data-path") == os.path.abspath("/data/calib.jsonl")   # MO 子进程路径被转成绝对路径
        assert _arg(cmd, "--save-dir") == save_dir
        assert _arg(cmd, "--sensitivity-scores-save-path") == tool.sensitivity_scores_save_path
        assert _arg(cmd, "--result-json") == os.path.join(save_dir, ".mo_result_tmp.json")
        assert "--reuse-damage-model" not in cmd
        assert call["timeout"] == 10800
        assert call["log_path"] == os.path.join(str(tmp_path), "aqt_results", "mo_sensitivity_subprocess.log")
        # MO 生成的 layer_configs 被复制给 AQT，首 trial 直接使用
        with open(tool.layer_configs_path, "r", encoding="utf-8") as f:
            assert json.load(f) == {"layer": {"weight_bits": 8, "act_scope": "per_token"}}

    def test_temporary_files_are_removed_after_the_run(self, tmp_path, monkeypatch, run_cmd):
        tool = self._tool(tmp_path, monkeypatch)
        run_cmd["on_call"] = self._ok_subprocess(tool)

        tool._run_mo_analysis(reuse_damage_model=False)

        save_dir = os.path.join(str(tmp_path), "aqt_results", "minmax")
        assert sorted(os.listdir(save_dir)) == ["mo_layer_configs.json"]

    def test_mo_config_and_disabled_layers_are_passed_through_json(self, tmp_path, monkeypatch, run_cmd):
        tool = self._tool(tmp_path, monkeypatch, mo_npu_type="Ascend910_9391")
        tool.config["unserializable"] = object()   # 非 JSON 类型不传给子进程
        seen = {}

        def on_call(cmd, n):
            with open(_arg(cmd, "--mo-config-json"), "r", encoding="utf-8") as f:
                seen["mo_config"] = json.load(f)
            with open(_arg(cmd, "--disabled-layers-json"), "r", encoding="utf-8") as f:
                seen["disabled_layers"] = json.load(f)

        run_cmd["on_call"] = on_call

        tool._run_mo_analysis(reuse_damage_model=False)

        assert seen["mo_config"]["mo_effective_bits"] == 6.0
        assert seen["mo_config"]["mo_npu_type"] == "Ascend910_9391"
        assert seen["mo_config"]["disabled_layers"] == ["lm_head"]
        assert "unserializable" not in seen["mo_config"]
        assert seen["disabled_layers"] == ["lm_head"]

    def test_re_solve_reuses_the_damage_model(self, tmp_path, monkeypatch, run_cmd):
        tool = self._tool(tmp_path, monkeypatch)
        run_cmd["on_call"] = self._ok_subprocess(tool)

        result = tool._run_mo_analysis(reuse_damage_model=True)

        assert result is not None
        assert "--reuse-damage-model" in run_cmd["calls"][0]["cmd"]

    def test_visible_devices_fall_back_to_the_quantization_cards(self, tmp_path, monkeypatch, run_cmd):
        tool = self._tool(tmp_path, monkeypatch)
        del tool.config["mo_visible_devices"]
        run_cmd["on_call"] = self._ok_subprocess(tool)

        tool._run_mo_analysis(reuse_damage_model=False)

        assert run_cmd["calls"][0]["cmd"].startswith("export ASCEND_RT_VISIBLE_DEVICES=0; ")

    def test_subprocess_failure_returns_none(self, tmp_path, monkeypatch, run_cmd, eq_log):
        tool = self._tool(tmp_path, monkeypatch)
        run_cmd["result"] = (False, "", "")

        assert tool._run_mo_analysis(reuse_damage_model=False) is None
        assert any("subprocess failed" in r.getMessage() for r in eq_log.records)
        assert not os.path.exists(tool.layer_configs_path)

    def test_failed_status_in_result_json_returns_none(self, tmp_path, monkeypatch, run_cmd, eq_log):
        tool = self._tool(tmp_path, monkeypatch)
        run_cmd["on_call"] = self._ok_subprocess(tool, status="failed")

        assert tool._run_mo_analysis(reuse_damage_model=False) is None
        assert any("failure status" in r.getMessage() for r in eq_log.records)
        # 结果临时文件同样被清理
        assert not os.path.exists(os.path.join(str(tmp_path), "aqt_results", "minmax", ".mo_result_tmp.json"))

    def test_missing_calibration_data_does_not_run(self, tmp_path, monkeypatch, run_cmd, eq_log):
        tool = self._tool(tmp_path, monkeypatch)
        del tool.config["quant_data_path"]

        assert tool._run_mo_analysis(reuse_damage_model=False) is None

        assert run_cmd["calls"] == []
        assert any("aqt_quant_data_path" in r.getMessage() for r in eq_log.records)

    def test_analysis_continues_when_mo_layer_configs_are_absent(self, tmp_path, monkeypatch, run_cmd):
        tool = self._tool(tmp_path, monkeypatch)
        run_cmd["on_call"] = self._ok_subprocess(tool, write_layer_configs=False)

        assert tool._run_mo_analysis(reuse_damage_model=False) is not None
        assert not os.path.exists(tool.layer_configs_path)


class TestResolveWithHigherBudget:
    def _tool(self, tmp_path, monkeypatch, **config):
        tool = make_tool(tmp_path, monkeypatch, {
            "sensitivity_method": "aumann_shapley",
            "mo_effective_bits": 6.0, "mo_effective_bits_step": 0.5, "mo_effective_bits_max": 8.0,
            **config,
        })
        calls = []
        monkeypatch.setattr(
            tool, "_run_mo_analysis",
            lambda reuse_damage_model: calls.append(reuse_damage_model) or {"save_dir": "x"},
        )
        return tool, calls

    def test_effective_bits_are_increased_by_one_step(self, tmp_path, monkeypatch, eq_log):
        tool, calls = self._tool(tmp_path, monkeypatch)

        assert tool.resolve_with_higher_budget() is True

        assert tool.config["mo_effective_bits"] == 6.5
        assert calls == [True]
        assert any("6.0 → 6.5" in r.getMessage() for r in eq_log.records)

    def test_effective_bits_can_reach_but_not_exceed_the_maximum(self, tmp_path, monkeypatch):
        tool, calls = self._tool(tmp_path, monkeypatch, mo_effective_bits=7.5)

        assert tool.resolve_with_higher_budget() is True
        assert tool.config["mo_effective_bits"] == 8.0
        assert calls == [True]

    def test_effective_bits_at_the_maximum_stops_the_search(self, tmp_path, monkeypatch, eq_log):
        tool, calls = self._tool(tmp_path, monkeypatch, mo_effective_bits=8.0)

        assert tool.resolve_with_higher_budget() is False

        assert tool.config["mo_effective_bits"] == 8.0
        assert calls == []
        assert any("已达上限" in r.getMessage() for r in eq_log.records)

    def test_failed_re_solve_returns_false(self, tmp_path, monkeypatch, eq_log):
        tool, _ = self._tool(tmp_path, monkeypatch)
        monkeypatch.setattr(tool, "_run_mo_analysis", lambda reuse_damage_model: None)

        assert tool.resolve_with_higher_budget() is False
        assert tool.config["mo_effective_bits"] == 6.5
        assert any("MO 重求解失败" in r.getMessage() for r in eq_log.records)

    def test_repeated_calls_keep_increasing_the_bits(self, tmp_path, monkeypatch):
        tool, calls = self._tool(tmp_path, monkeypatch, mo_effective_bits_max=16.0)

        for _ in range(3):
            assert tool.resolve_with_higher_budget() is True

        assert tool.config["mo_effective_bits"] == 7.5
        assert calls == [True, True, True]


class TestRun:
    def test_creates_per_run_schema_files(self, tmp_path, monkeypatch, run_cmd):
        tool = make_tool(tmp_path, monkeypatch, {"is_mm": True})

        schema_path, schema_re_path = tool.run(run_id=2)

        save_dir = os.path.join(str(tmp_path), "aqt_results", "run002")
        assert schema_path == os.path.join(save_dir, "hybrid_quant_schema.json")
        assert schema_re_path == os.path.join(save_dir, "hybrid_quant_schema_re.json")
        assert os.path.isdir(save_dir)
        [call] = run_cmd["calls"]
        assert _arg(call["cmd"], "--hybrid-quant-schema-path") == schema_path
        assert _arg(call["cmd"], "--hybrid-quant-schema-re-path") == schema_re_path
        assert _arg(call["cmd"], "--layer-configs-path") == tool.layer_configs_path
        assert _arg(call["cmd"], "--initial-configs-rules-path") == tool.initial_configs_rules_path
        assert _arg(call["cmd"], "--sensitivity-scores-save-path") == tool.sensitivity_scores_save_path
        assert call["cmd"].endswith("--is-mm ")
        assert call["timeout"] == 10800
        assert call["log_path"] == os.path.join(str(tmp_path), "aqt_results", "run.log")

    def test_launch_failure_is_logged_with_stdout_tail(self, tmp_path, monkeypatch, run_cmd, eq_log):
        tool = make_tool(tmp_path, monkeypatch)
        run_cmd["result"] = (False, "line-1\nValueError: boom\n", "")

        schema_path, _ = tool.run(run_id=1)

        assert schema_path.endswith("hybrid_quant_schema.json")
        assert any("AQT failed to get hybrid quant schema" in r.getMessage() for r in eq_log.records)
        assert any("ValueError: boom" in r.getMessage() for r in eq_log.records)

    def test_launch_failure_stdout_tail_is_limited_to_50_lines(self, tmp_path, monkeypatch, run_cmd, eq_log):
        tool = make_tool(tmp_path, monkeypatch)
        run_cmd["result"] = (False, "".join(f"line {i}\n" for i in range(80)), "")

        tool.run(run_id=1)

        tail = [r.getMessage() for r in eq_log.records if "AQT launch stdout" in r.getMessage()][0]
        assert "line 0\n" not in tail
        assert "line 30" in tail and "line 79" in tail
