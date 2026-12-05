# -*- coding: utf-8 -*-
"""src/modules/bencher.py 的单元测试：AISBench 模型配置生成、命令拼装、结果解析与 warmup 故障检测。"""
import csv
import json
import os
import shlex
import types

import pytest

from src.modules import bencher as bencher_module
from src.modules.bencher import AisBencher
from src.utils.shell import ShellRunner


DATASETS = {
    "ceval": {"config_name": "cevaldataset", "target_accuracy": 70.0},
    "boolq": {"config_name": "boolq", "target_accuracy": 80.0},
}


def make_bencher(tmp_path, monkeypatch, datasets=DATASETS, aisbench=None, eval_config_extra=None, server_args=None):
    model_dir = tmp_path / "ais_bench" / "models" / "vllm_api"
    model_dir.mkdir(parents=True, exist_ok=True)
    eval_config = {
        "datasets": datasets,
        "disable_qwen_thinking": False,
        **(eval_config_extra or {}),
        "aisbench": {
            "model_config": {"directory": str(model_dir), "name_suffix": "t1"},
            "log_dir": str(tmp_path / "aisbench_logs"),
            "work_dir": str(tmp_path / "aisbench_outputs"),
            **(aisbench or {}),
        },
    }
    server_config = {
        "host": "localhost",
        "port": 8000,
        "args": {"served-model-name": "eq-model", **(server_args or {})},
    }
    return AisBencher(
        eval_config=eval_config,
        server_config=server_config,
        quantized_model_path="/ws/quantized_weights",
        current_run_dir=str(tmp_path / "current_run"),
        run_id=2,
        child_cwd=str(tmp_path),
    )


@pytest.fixture
def run_cmd(monkeypatch):
    calls = []
    state = {"on_call": None}

    def fake_run_cmd(cmd, timeout=None, log_path=None, cwd=None):
        calls.append({"cmd": cmd, "timeout": timeout, "log_path": log_path, "cwd": cwd})
        if state["on_call"]:
            return state["on_call"](cmd, len(calls))
        return True, "", ""

    monkeypatch.setattr(ShellRunner, "run_cmd", staticmethod(fake_run_cmd))
    state["calls"] = calls
    return state


def write_output_folder(base, dataset_rows, timestamp="20250628_151326"):
    """模拟 ais_bench 的输出目录：<work-dir>/outputs/default/<时间戳>/{summary,results,predictions}。"""
    output_dir = os.path.join(str(base), "outputs", "default", timestamp)
    summary_dir = os.path.join(output_dir, "summary")
    results_dir = os.path.join(output_dir, "results", "vllm-api-general-chat")
    predictions_dir = os.path.join(output_dir, "predictions", "vllm-api-general-chat")
    for directory in (summary_dir, results_dir, predictions_dir):
        os.makedirs(directory, exist_ok=True)
    csv_path = os.path.join(summary_dir, f"summary_{timestamp}.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "version", "metric", "mode", "vllm-api-general-chat"])
        writer.writerows(dataset_rows)
    with open(os.path.join(results_dir, "cevaldataset.json"), "w", encoding="utf-8") as f:
        json.dump({"accuracy": [78.97]}, f)
    with open(os.path.join(predictions_dir, "cevaldataset.json"), "w", encoding="utf-8") as f:
        json.dump({"origin_prompt": ["q1"]}, f)
    return output_dir, csv_path


class TestInit:
    def test_defaults_from_config(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)

        assert bencher.binary == "ais_bench"
        assert bencher.global_mode == "all"
        assert bencher.timeout == 7200
        assert bencher.default_request_rate == 1
        assert bencher.cleanup_generated_config is True
        assert bencher.last_warmup_failed is False
        assert bencher.served_model_name == "eq-model"
        assert bencher.host_ip == "localhost"
        assert bencher.host_port == 8000
        assert bencher.child_cwd == str(tmp_path)
        assert bencher.run_id == 2

    def test_aisbench_overrides(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch, aisbench={
            "binary": "ais_bench_dev", "mode": "chat", "timeout": 60, "request_rate": 4,
            "cleanup_model_config": False, "host_ip": "127.0.0.1", "host_port": "9000",
        }, eval_config_extra={"disable_qwen_thinking": True})

        assert bencher.binary == "ais_bench_dev"
        assert bencher.global_mode == "chat"
        assert bencher.timeout == 60
        assert bencher.default_request_rate == 4
        assert bencher.cleanup_generated_config is False
        assert bencher.disable_thinking is True
        assert bencher.host_ip == "127.0.0.1"
        assert bencher.host_port == "9000"       # 原样保留配置值，写模型配置时再转成 int

    def test_missing_served_model_name_raises(self, tmp_path, monkeypatch):
        with pytest.raises(KeyError, match="served-model-name"):
            make_bencher(tmp_path, monkeypatch, server_args={"served-model-name": ""})

    def test_served_model_name_accepts_underscore_spelling(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch, server_args={"served-model-name": None, "served_model_name": "m"})

        assert bencher.served_model_name == "m"

    def test_empty_datasets_only_warn(self, tmp_path, monkeypatch, eq_log):
        bencher = make_bencher(tmp_path, monkeypatch, datasets={})

        assert bencher.datasets == {}
        assert any("is empty" in r.getMessage() for r in eq_log.records)


class TestPrepareModelConfigHandle:
    def test_explicit_directory_and_suffix(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)

        bencher._prepare_model_config_handle()

        assert bencher.model_config_name == "vllm_api_general_chat_t1"
        assert bencher.model_config_path.name == "vllm_api_general_chat_t1.py"

    def test_auto_suffix_contains_run_id(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch, aisbench={"model_config": {"directory": str(tmp_path)}})

        bencher._prepare_model_config_handle()

        assert bencher.model_config_name.startswith("vllm_api_general_chat_trial002_")

    def test_suffix_is_sanitized(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch, aisbench={
            "model_config": {"directory": str(tmp_path), "name_suffix": "trial 1/2026"},
        })

        bencher._prepare_model_config_handle()

        assert bencher.model_config_name == "vllm_api_general_chat_trial_1_2026"

    def test_missing_directory_raises(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch, aisbench={
            "model_config": {"directory": str(tmp_path / "no_such_dir")},
        })

        with pytest.raises(FileNotFoundError):
            bencher._prepare_model_config_handle()

    def test_locates_the_ais_bench_package_when_no_directory_is_configured(self, tmp_path, monkeypatch):
        package_dir = tmp_path / "site-packages" / "ais_bench"
        models_dir = package_dir / "benchmark" / "configs" / "models" / "vllm_api"
        models_dir.mkdir(parents=True)
        monkeypatch.setattr(
            bencher_module.importlib.util, "find_spec",
            lambda name: types.SimpleNamespace(submodule_search_locations=[str(package_dir)]),
        )
        bencher = make_bencher(tmp_path, monkeypatch, aisbench={"model_config": {}})

        bencher._prepare_model_config_handle()

        assert bencher.model_config_dir == models_dir

    def test_ais_bench_not_installed_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(bencher_module.importlib.util, "find_spec", lambda name: None)
        bencher = make_bencher(tmp_path, monkeypatch, aisbench={"model_config": {}})

        with pytest.raises(ImportError, match="ais_bench"):
            bencher._prepare_model_config_handle()


class TestWriteModelConfig:
    def _write(self, tmp_path, monkeypatch, **kwargs):
        bencher = make_bencher(tmp_path, monkeypatch, **kwargs)
        bencher._prepare_model_config_handle()
        bencher._write_model_config(request_rate=2)
        with open(bencher.model_config_path, "r", encoding="utf-8") as f:
            return f.read()

    def test_chat_model_config_content(self, tmp_path, monkeypatch):
        content = self._write(tmp_path, monkeypatch)

        assert content.startswith("from ais_bench.benchmark.models import VLLMCustomAPIChat\n")
        assert "from ais_bench.benchmark.utils.model_postprocessors import extract_non_reasoning_content" in content
        assert "type=VLLMCustomAPIChat," in content
        assert "abbr='vllm-api-general-chat'," in content
        assert "path='/ws/quantized_weights'," in content
        assert "model='eq-model'," in content
        assert "request_rate=2," in content
        assert "retry=2," in content
        assert "host_ip='localhost'," in content
        assert "host_port=8000," in content          # 能转成 int 的端口按数字写出
        assert "max_out_len=512," in content
        assert "batch_size=1," in content
        assert "trust_remote_code=False," in content
        assert "'temperature': 0.5" in content and "'repetition_penalty': 1.03" in content
        assert "pred_postprocessor=dict(type=extract_non_reasoning_content)" in content
        compile(content, "model_config.py", "exec")   # 生成的是合法的 Python 配置文件

    def test_non_chat_model_config(self, tmp_path, monkeypatch):
        content = self._write(tmp_path, monkeypatch, aisbench={
            "model_config": {"directory": str(tmp_path / "ais_bench" / "models" / "vllm_api"),
                             "use_chat_template": False, "type": "VLLMCustomAPI"},
        })

        assert "from ais_bench.benchmark.models import VLLMCustomAPI\n" in content
        assert "type=VLLMCustomAPI," in content

    def test_unknown_model_type_falls_back_to_chat(self, tmp_path, monkeypatch):
        content = self._write(tmp_path, monkeypatch, aisbench={
            "model_config": {"directory": str(tmp_path / "ais_bench" / "models" / "vllm_api"), "type": "Unknown"},
        })

        assert "type=VLLMCustomAPIChat," in content

    def test_disabled_thinking_is_passed_via_chat_template_kwargs(self, tmp_path, monkeypatch):
        content = self._write(tmp_path, monkeypatch, eval_config_extra={"disable_qwen_thinking": True})

        assert "'chat_template_kwargs': {'enable_thinking': False}" in content

    def test_postprocessor_can_be_disabled(self, tmp_path, monkeypatch):
        content = self._write(tmp_path, monkeypatch, aisbench={"pred_postprocessor": None})

        assert "model_postprocessors" not in content
        assert "pred_postprocessor" not in content

    def test_explicit_host_port_is_normalized_to_int(self, tmp_path, monkeypatch):
        content = self._write(tmp_path, monkeypatch, aisbench={"host_port": "9000"})

        assert "host_port=9000," in content

    def test_non_numeric_host_port_is_kept_as_string(self, tmp_path, monkeypatch):
        content = self._write(tmp_path, monkeypatch, aisbench={"host_port": "http"})

        assert "host_port='http'," in content

    def test_write_without_prepared_handle_raises(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)

        with pytest.raises(RuntimeError, match="not been prepared"):
            bencher._write_model_config()


class TestBuildCommand:
    def _command(self, tmp_path, monkeypatch, dataset_cfg=None, alias="ceval", **kwargs):
        bencher = make_bencher(tmp_path, monkeypatch, **kwargs)
        bencher._prepare_model_config_handle()
        return bencher._build_command(alias, dataset_cfg or {"config_name": "cevaldataset"})

    def test_basic_command(self, tmp_path, monkeypatch):
        cmd = self._command(tmp_path, monkeypatch)
        work_dir = os.path.join(str(tmp_path), "aisbench_outputs")

        assert cmd == (
            "ais_bench --models vllm_api_general_chat_t1 --datasets cevaldataset --mode all "
            f"--work-dir {shlex.quote(work_dir)} --merge-ds"
        )

    def test_config_name_is_required(self, tmp_path, monkeypatch):
        with pytest.raises(KeyError, match="config_name"):
            self._command(tmp_path, monkeypatch, dataset_cfg={"target_accuracy": 1.0})

    def test_dataset_mode_overrides_the_global_mode(self, tmp_path, monkeypatch):
        cmd = self._command(tmp_path, monkeypatch, {"config_name": "gsm8k", "mode": "gen"}, alias="gsm8k")

        assert cmd.startswith("ais_bench --models vllm_api_general_chat_t1 --datasets gsm8k --mode gen ")

    def test_work_dir_is_quoted(self, tmp_path, monkeypatch):
        cmd = self._command(tmp_path, monkeypatch, {"config_name": "gsm8k"}, alias="gsm8k", aisbench={"work_dir": "/ws/out dir"})

        assert "--work-dir '/ws/out dir'" in cmd

    @pytest.mark.parametrize("alias, config_name", [
        ("ceval", "cevaldataset"), ("mmlu", "mmlu"), ("cmmlu", "cmmlu"),
        ("suite", "cevaldataset"), ("ceval", "suite"),
    ])
    def test_merged_datasets_get_merge_ds(self, tmp_path, monkeypatch, alias, config_name):
        cmd = self._command(tmp_path, monkeypatch, {"config_name": config_name}, alias=alias)

        assert cmd.endswith(" --merge-ds")

    def test_normal_datasets_do_not_get_merge_ds(self, tmp_path, monkeypatch):
        cmd = self._command(tmp_path, monkeypatch, {"config_name": "gsm8k"}, alias="gsm8k")

        assert "--merge-ds" not in cmd

    def test_extra_args_come_before_the_work_dir(self, tmp_path, monkeypatch):
        cmd = self._command(
            tmp_path, monkeypatch, {"config_name": "gsm8k", "extra_args": ["--debug", ""]},
            alias="gsm8k", aisbench={"extra_args": "--reuse 2"},
        )
        work_dir = os.path.join(str(tmp_path), "aisbench_outputs")

        # 全局 extra_args 在前，数据集 extra_args 在后，空串被丢弃；--work-dir 始终在最后
        assert cmd == (
            "ais_bench --models vllm_api_general_chat_t1 --datasets gsm8k --mode all "
            f"--reuse 2 --debug --work-dir {shlex.quote(work_dir)}"
        )

    @pytest.mark.parametrize("extra", ["--work-dir /x", "-w /x", "-w=/x"])
    def test_explicit_work_dir_in_extra_args_is_not_duplicated(self, tmp_path, monkeypatch, extra):
        cmd = self._command(tmp_path, monkeypatch, {"config_name": "gsm8k"}, alias="gsm8k", aisbench={"extra_args": extra})

        # extra_args 里已指定工作目录时不再追加 --work-dir
        assert cmd == f"ais_bench --models vllm_api_general_chat_t1 --datasets gsm8k --mode all {extra}"


class TestLogAndResults:
    def test_write_log(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)

        log_path = bencher._write_log("ceval", "ais_bench ...", "out", "err")

        assert log_path == os.path.join(str(tmp_path), "aisbench_logs", "ceval_trial002.log")
        with open(log_path, "r", encoding="utf-8") as f:
            content = f.read()
        assert content == "[COMMAND]\nais_bench ...\n\n[STDOUT]\nout\n\n[STDERR]\nerr\n"

    def test_write_log_falls_back_to_the_run_directory(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch, aisbench={"log_dir": None})

        log_path = bencher._write_log("boolq", "cmd", "", "")

        assert log_path == os.path.join(str(tmp_path), "current_run", "aisbench_logs", "boolq_trial002.log")

    def test_extract_output_path(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)
        (tmp_path / "outputs" / "default" / "20250628_151326").mkdir(parents=True)

        # 相对路径按子进程工作目录解析；日志里的正斜杠在 Windows 上也原样保留
        assert bencher._extract_output_path("Current exp folder: outputs/default/20250628_151326") == os.path.join(
            str(tmp_path), "outputs/default/20250628_151326"
        )
        # 绝对路径原样返回（Windows 下需要带盘符才算绝对路径）
        absolute = os.path.join(tmp_path.anchor, "abs", "out")
        assert bencher._extract_output_path(f"Current exp folder: {absolute}") == absolute
        assert bencher._extract_output_path("nothing here") is None

    def test_extract_output_path_for_missing_relative_folder(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)

        # 相对路径在子进程工作目录下找不到时，仍按子进程工作目录拼出路径（不抛异常）
        assert bencher._extract_output_path("Current exp folder: outputs/default/missing") == os.path.join(
            str(tmp_path), "outputs/default/missing"
        )

    def test_parse_results_from_files(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)
        output_dir, _ = write_output_folder(tmp_path, [["cevaldataset", "-", "accuracy", "gen", "78.97"]])

        accuracy, result_data = bencher._parse_results_from_files(
            f"Current exp folder: {output_dir}", "ceval", DATASETS["ceval"]
        )

        assert accuracy == 78.97
        assert result_data["output_path"] == output_dir
        assert result_data["summary"]["dataset"] == "cevaldataset"
        assert result_data["summary"]["metric"] == "accuracy"
        assert result_data["results"]["data"] == {"accuracy": [78.97]}
        assert result_data["predictions"]["data"] == {"origin_prompt": ["q1"]}

    def test_parse_results_prefers_the_newest_summary(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)
        _, old_csv = write_output_folder(tmp_path, [["cevaldataset", "-", "accuracy", "gen", "1.0"]], "20250101_000000")
        _, new_csv = write_output_folder(tmp_path, [["cevaldataset", "-", "accuracy", "gen", "88.0"]], "20250628_151326")
        os.utime(old_csv, (1_600_000_000, 1_600_000_000))
        os.utime(new_csv, (1_700_000_000, 1_700_000_000))

        summary = bencher._parse_summary_csv(os.path.join(str(tmp_path), "outputs", "default", "20250628_151326"),
                                             "ceval", DATASETS["ceval"])

        assert summary["accuracy"] == 88.0

    def test_parse_results_returns_none_when_output_is_unusable(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)
        cfg = DATASETS["ceval"]

        assert bencher._parse_results_from_files("no folder line", "ceval", cfg) == (None, None)
        assert bencher._parse_results_from_files("Current exp folder: /no/such/dir", "ceval", cfg) == (None, None)
        # 有输出目录但没有 summary
        empty_output = tmp_path / "outputs" / "empty"
        empty_output.mkdir(parents=True)
        assert bencher._parse_results_from_files(f"Current exp folder: {empty_output}", "ceval", cfg) == (None, None)

    def test_parse_summary_csv_falls_back_to_first_row(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)
        output_dir, _ = write_output_folder(tmp_path, [["somethingelse", "-", "accuracy", "gen", "55.5"]])

        summary = bencher._parse_summary_csv(output_dir, "ceval", DATASETS["ceval"])

        assert summary["dataset"] == "somethingelse"
        assert summary["accuracy"] == 55.5

    def test_parse_summary_csv_without_numeric_value(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)
        output_dir, csv_path = write_output_folder(tmp_path, [["cevaldataset", "-", "accuracy", "gen", "n/a"]])

        assert bencher._parse_summary_csv(output_dir, "ceval", DATASETS["ceval"]) is None
        os.remove(csv_path)
        assert bencher._parse_summary_csv(output_dir, "ceval", DATASETS["ceval"]) is None

    def test_save_result_data(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)
        output_dir, _ = write_output_folder(tmp_path, [["cevaldataset", "-", "accuracy", "gen", "78.97"]])
        accuracy, result_data = bencher._parse_results_from_files(f"Current exp folder: {output_dir}", "ceval", DATASETS["ceval"])

        assert accuracy == 78.97
        bencher._save_result_data("ceval", result_data)

        saved = os.path.join(str(tmp_path), "current_run", "aisbench_results", "trial002", "ceval")
        assert sorted(os.listdir(saved)) == ["metadata.json", "predictions.json", "results.json", "summary.json"]
        with open(os.path.join(saved, "metadata.json"), "r", encoding="utf-8") as f:
            metadata = json.load(f)
        assert metadata["dataset_alias"] == "ceval"
        assert metadata["run_id"] == 2
        assert metadata["has_predictions"] is True
        # predictions 直接复制原始文件
        with open(os.path.join(saved, "predictions.json"), "r", encoding="utf-8") as f:
            assert json.load(f) == {"origin_prompt": ["q1"]}


class TestParseAccuracy:
    def test_custom_regex_has_priority(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)

        assert bencher._parse_accuracy("score: 1.0\nMyAcc = 66.6%", "d", {"result_regex": r"MyAcc = ([\d\.]+)%?"}) == 66.6

    def test_dataset_metric_keys(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)

        logs = "final_accuracy: 50.0\nf1: 0.75\n"
        assert bencher._parse_accuracy(logs, "d", {"metric_keys": ["f1"]}) == 0.75
        # 未配置 metric_keys 时按默认顺序 final_accuracy → accuracy → score 匹配
        assert bencher._parse_accuracy(logs, "d", {}) == 50.0

    def test_last_match_wins_and_percent_sign_is_stripped(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)

        assert bencher._parse_accuracy("accuracy: 10%\naccuracy=72.5%", "d", {}) == 72.5

    def test_defaults_to_zero_when_nothing_matches(self, tmp_path, monkeypatch, eq_log):
        bencher = make_bencher(tmp_path, monkeypatch)

        assert bencher._parse_accuracy("no numbers here", "ceval", {}) == 0.0
        assert any("Could not parse accuracy" in r.getMessage() for r in eq_log.records)


@pytest.fixture
def vllm_log_path(tmp_path, monkeypatch):
    """本次运行目录下的 vllm_server.log（warmup 故障检测会读取它的末尾 200 行）。"""
    (tmp_path / "current_run").mkdir(parents=True, exist_ok=True)
    return os.path.join(str(tmp_path), "current_run", "vllm_server.log")


class TestDetectWarmupFailure:
    @pytest.mark.parametrize("signal_text", [
        "No available shared memory broadcast block found in 60s",
        "Internal Server Error",
        "event wait timeout",
        "error 507011",
        "leaked shared_memory objects",
    ])
    def test_signals_in_command_output(self, tmp_path, monkeypatch, signal_text):
        bencher = make_bencher(tmp_path, monkeypatch)

        assert bencher._detect_warmup_failure(f"ais-bench output\n{signal_text}\n") is True

    def test_signal_only_in_the_vllm_log_tail(self, tmp_path, monkeypatch, eq_log, vllm_log_path):
        bencher = make_bencher(tmp_path, monkeypatch)
        with open(vllm_log_path, "w", encoding="utf-8") as f:
            f.write("".join(f"filler line {i}\n" for i in range(250)))
            f.write("EngineCore failed: no available shared memory broadcast block found in 60s\n")

        assert bencher._detect_warmup_failure("") is True
        assert any("detected in vLLM log" in r.getMessage() for r in eq_log.records)

    def test_signal_beyond_the_last_200_lines_is_ignored(self, tmp_path, monkeypatch, vllm_log_path):
        bencher = make_bencher(tmp_path, monkeypatch)
        with open(vllm_log_path, "w", encoding="utf-8") as f:
            f.write("Internal Server Error\n")
            f.write("".join(f"filler line {i}\n" for i in range(250)))

        assert bencher._detect_warmup_failure("") is False

    def test_healthy_runs_are_not_flagged(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)

        assert bencher._detect_warmup_failure("all good\naccuracy: 70.0") is False
        assert bencher._detect_warmup_failure(None) is False

    def test_unreadable_vllm_log_is_ignored(self, tmp_path, monkeypatch):
        bencher = make_bencher(tmp_path, monkeypatch)
        # vllm_server.log 的位置被一个目录占住，读取失败不能影响主流程
        os.makedirs(os.path.join(str(tmp_path), "current_run", "vllm_server.log"))

        assert bencher._detect_warmup_failure("") is False


class TestRun:
    def test_runs_every_dataset_and_saves_results(self, tmp_path, monkeypatch, run_cmd):
        write_output_folder(tmp_path, [["cevaldataset", "-", "accuracy", "gen", "78.97"]])
        run_cmd["on_call"] = lambda cmd, n: (True, "Current exp folder: outputs/default/20250628_151326\n", "")
        bencher = make_bencher(tmp_path, monkeypatch)

        results = bencher.run()

        assert results == {"ceval": 78.97, "boolq": 78.97}
        assert [c["cwd"] for c in run_cmd["calls"]] == [str(tmp_path)] * 2
        assert all(c["timeout"] == 7200 for c in run_cmd["calls"])
        # 模型配置文件在评测结束后被清理
        assert not bencher.model_config_path.exists()
        assert os.path.isdir(os.path.join(str(tmp_path), "current_run", "aisbench_results", "trial002"))

    def test_no_datasets_returns_empty_results(self, tmp_path, monkeypatch, run_cmd):
        bencher = make_bencher(tmp_path, monkeypatch, datasets={})

        assert bencher.run() == {}
        assert run_cmd["calls"] == []

    def test_failed_command_scores_zero(self, tmp_path, monkeypatch, run_cmd):
        run_cmd["on_call"] = lambda cmd, n: (False, "ais_bench crashed", "")
        bencher = make_bencher(tmp_path, monkeypatch)

        results = bencher.run()

        assert results == {"ceval": 0.0, "boolq": 0.0}
        assert bencher.last_warmup_failed is False

    def test_warmup_failure_sets_the_retry_flag(self, tmp_path, monkeypatch, run_cmd):
        run_cmd["on_call"] = lambda cmd, n: (False, "Internal Server Error", "")
        bencher = make_bencher(tmp_path, monkeypatch)

        results = bencher.run()

        # 命令失败不触发早停，剩下的数据集照常评测
        assert results == {"ceval": 0.0, "boolq": 0.0}
        assert bencher.last_warmup_failed is True
        assert len(run_cmd["calls"]) == 2

    def test_failed_command_with_early_stop_skips_the_remaining_datasets(self, tmp_path, monkeypatch, run_cmd):
        run_cmd["on_call"] = lambda cmd, n: (False, "ais_bench crashed", "")
        bencher = make_bencher(tmp_path, monkeypatch)

        results = bencher.run(early_stop_fn=lambda alias, accuracy: accuracy >= 50.0)

        assert results == {"ceval": 0.0}
        assert len(run_cmd["calls"]) == 1

    def test_zero_accuracy_with_warmup_signal_sets_the_retry_flag(self, tmp_path, monkeypatch, run_cmd):
        run_cmd["on_call"] = lambda cmd, n: (True, "accuracy: 0.0\nERROR: event wait timeout", "")
        bencher = make_bencher(tmp_path, monkeypatch)

        results = bencher.run()

        assert results == {"ceval": 0.0, "boolq": 0.0}
        assert bencher.last_warmup_failed is True

    def test_falls_back_to_log_parsing_when_result_files_are_missing(self, tmp_path, monkeypatch, run_cmd, eq_log):
        run_cmd["on_call"] = lambda cmd, n: (True, "Some noise\naccuracy: 61.5\n", "")
        bencher = make_bencher(tmp_path, monkeypatch)

        results = bencher.run()

        assert results == {"ceval": 61.5, "boolq": 61.5}
        assert any("using log parsing fallback" in r.getMessage() for r in eq_log.records)

    def test_early_stop_skips_the_remaining_datasets(self, tmp_path, monkeypatch, run_cmd):
        run_cmd["on_call"] = lambda cmd, n: (True, "accuracy: 10.0\n", "")
        bencher = make_bencher(tmp_path, monkeypatch)
        checked = []

        results = bencher.run(early_stop_fn=lambda alias, acc: checked.append((alias, acc)) or acc >= 50.0)

        assert results == {"ceval": 10.0}
        assert checked == [("ceval", 10.0)]
        assert len(run_cmd["calls"]) == 1

    def test_missing_model_config_directory_returns_no_results(self, tmp_path, monkeypatch, run_cmd, eq_log):
        bencher = make_bencher(tmp_path, monkeypatch, aisbench={
            "model_config": {"directory": str(tmp_path / "no_such_dir")},
        })

        assert bencher.run() == {}
        assert run_cmd["calls"] == []
        assert any("Failed to prepare ais_bench model config" in r.getMessage() for r in eq_log.records)

    def test_generated_model_config_is_kept_when_cleanup_is_disabled(self, tmp_path, monkeypatch, run_cmd):
        run_cmd["on_call"] = lambda cmd, n: (True, "accuracy: 1.0\n", "")
        bencher = make_bencher(tmp_path, monkeypatch, aisbench={"cleanup_model_config": False})

        bencher.run()

        assert bencher.model_config_path.exists()
