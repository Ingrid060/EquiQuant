# -*- coding: utf-8 -*-
"""src/utils/global_args.py 的单元测试：config.yaml 的归一化与校验。

GlobalConfig() 固定读取当前目录下的 config/config.yaml，所以每个用例都先
chdir 到临时目录并写一份最小可用的配置。
"""
import copy
import glob
import os

import pytest
import yaml

from src.utils import global_args
from src.utils import paths
from src.utils.global_args import GlobalConfig

MINIMAL_CONFIG = {
    "base_model_path": "/tmp/models/qwen",
    "workspace_base_dir": "ws",
    "quantization_template_config": {"v1": {"metadata": {"config_id": "test-w4a8"}}},
}


def _write_config(tmp_path, monkeypatch, overrides=None, drop=()):
    cfg = copy.deepcopy(MINIMAL_CONFIG)
    for key in drop:
        cfg.pop(key, None)
    cfg.update(overrides or {})
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "config.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8"
    )
    return cfg


def _load(tmp_path, monkeypatch, overrides=None, drop=()):
    _write_config(tmp_path, monkeypatch, overrides, drop)
    return GlobalConfig()


class TestWorkspace:
    def test_all_workspace_directories_are_resolved_under_base_dir(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch)
        base = os.path.join(str(tmp_path), "ws")

        workspace = config.raw_config["workspace"]
        assert workspace["base_dir"] == base
        assert os.path.isdir(base)
        assert workspace["log_dir"] == os.path.join(base, "logs")
        assert workspace["aisbench_log_dir"] == os.path.join(base, "aisbench_logs")
        assert workspace["aisbench_work_dir"] == os.path.join(base, "aisbench_outputs")
        assert workspace["aqt_results_dir"] == os.path.join(base, "aqt_results")
        assert os.environ[paths.ENV_WORKSPACE_BASE_DIR] == base

    def test_directory_names_come_from_config(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {
            "workspace_current_run_dir": "run",
            "workspace_best_weights_dir": "best",
            "workspace_quant_weights_dir": "weights",
            "aisbench_log_dir": "my_logs",
            "aisbench_work_dir": "my_outputs",
            "aqt_results_dir": "my_aqt",
        })

        workspace = config.raw_config["workspace"]
        base = os.path.join(str(tmp_path), "ws")
        assert workspace["current_run_dir"] == "run"
        assert workspace["best_weights_dir"] == "best"
        assert workspace["quant_weights_dir"] == "weights"
        assert workspace["aisbench_log_dir"] == os.path.join(base, "my_logs")
        assert workspace["aisbench_work_dir"] == os.path.join(base, "my_outputs")
        assert workspace["aqt_results_dir"] == os.path.join(base, "my_aqt")

    def test_environment_variables_override_workspace_directories(self, tmp_path, monkeypatch):
        env_results = str(tmp_path / "aqt_from_env")
        monkeypatch.setenv(paths.ENV_AQT_RESULTS_DIR, env_results)

        config = _load(tmp_path, monkeypatch, {"aqt_results_dir": "my_aqt"})

        assert config.raw_config["workspace"]["aqt_results_dir"] == os.path.abspath(env_results)


class TestValidation:
    def test_missing_base_model_path_raises(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="base_model_path"):
            _load(tmp_path, monkeypatch, drop=("base_model_path",))

    def test_unsupported_quantization_tool_raises(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="quantization_tool"):
            _load(tmp_path, monkeypatch, {"quantization_tool": "gptq"})

    def test_llmcompressor_rejects_multi_card(self, tmp_path, monkeypatch):
        overrides = {
            "quantization_tool": "llmcompressor",
            "quantization_visible_devices": "0,1",
        }

        with pytest.raises(ValueError, match="multi-card"):
            _load(tmp_path, monkeypatch, overrides)

    def test_msmodelslim_requires_template_config(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="quantization_template_config"):
            _load(tmp_path, monkeypatch, {"quantization_template_config": None})

    def test_disabled_aqt_raises(self, tmp_path, monkeypatch):
        # 开关在 config.yaml 里的键名是 `enabled`
        with pytest.raises(ValueError, match="AQT is disabled"):
            _load(tmp_path, monkeypatch, {"enabled": False})

    def test_invalid_sensitivity_metric_raises(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="aqt_sensitivity_metric"):
            _load(tmp_path, monkeypatch, {"aqt_sensitivity_metric": "snr_db"})

    def test_invalid_sensitivity_method_raises(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="aqt_sensitivity_method"):
            _load(tmp_path, monkeypatch, {"aqt_sensitivity_method": "hessian"})


class TestQuantization:
    def test_msmodelslim_defaults(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch)
        quantization = config.raw_config["quantization"]

        assert config.raw_config["quantization_tool"] == "msmodelslim"
        assert quantization["w_bit"] == 4
        assert quantization["a_bit"] == 8
        assert quantization["visible_devices"] == "0"
        assert quantization["model_type"] == "Qwen3-32B"
        assert quantization["device"] == "npu"
        assert quantization["trust_remote_code"] is True
        assert quantization["is_mm"] is False
        assert quantization["is_deepseek_v32"] is False
        assert quantization["template_config"] == MINIMAL_CONFIG["quantization_template_config"]

    def test_msmodelslim_bits_prefer_template_over_legacy_fields(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {
            "quantization_template_config": {"w_bit": 8, "a_bit": 16},
            "quantization_w_bit": 4,
            "quantization_a_bit": 8,
        })

        assert config.raw_config["quantization"]["w_bit"] == 8
        assert config.raw_config["quantization"]["a_bit"] == 16

    def test_msmodelslim_bits_fall_back_to_legacy_fields(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {"quantization_w_bit": 8, "quantization_a_bit": 8})

        assert config.raw_config["quantization"]["w_bit"] == 8
        assert config.raw_config["quantization"]["a_bit"] == 8

    def test_template_config_is_deep_copied(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch)

        config.raw_config["quantization"]["template_config"]["v1"]["injected"] = True

        assert "injected" not in config.user_config["quantization_template_config"]["v1"]

    def test_llmcompressor_defaults(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {
            "quantization_tool": "llmcompressor",
            "quantization_visible_devices": "6",
        })
        quantization = config.raw_config["quantization"]

        assert quantization == {
            "enable_smooth_quant": False,
            "smooth_strength": 0.8,
            "visible_devices": "6",
            "model_type": "Qwen3-32B",
            "device": "npu",
            "calib_data_path": "",
            "num_calibration_samples": 512,
            "max_sequence_length": 2048,
            "modifier": "PTQ",
        }
        # 非 msmodelslim 不追加 vllm 的 quantization 参数
        assert "quantization" not in config.raw_config["vllm_server"]["args"]

    def test_modeloptimizer_block(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {"quantization_tool": "modeloptimizer"})
        quantization = config.raw_config["quantization"]

        assert quantization["calib_samples"] == 512
        assert quantization["batch_size"] == 16
        assert quantization["effective_bits"] == 8.0
        assert quantization["search_space"] == "fp8,int4_awq"


class TestStrategy:
    def test_initial_fallback_defaults_to_lm_head(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch)

        assert config.raw_config["strategy"] == {"initial_fallback_layers": ["lm_head"]}
        assert config.raw_config["tuning_strategy"] == {
            "initial_layer_configs": [],
            "upgrade_schemes": [],
        }
        assert config.raw_config["disable_names"] == []

    def test_tuning_strategy_is_passed_through(self, tmp_path, monkeypatch):
        tuning = {
            "initial_layer_configs": [{"regex": "lm_head", "config": "float"}],
            "upgrade_schemes": [{"regex": ".*", "path": ["w4a8_dynamic", "float"]}],
        }
        config = _load(tmp_path, monkeypatch, {
            "tuning_strategy": tuning,
            "strategy_initial_fallback_layers": ["lm_head", "embed_tokens"],
            "disable_names": ["lm_head"],
        })

        assert config.raw_config["tuning_strategy"] == tuning
        assert config.raw_config["strategy"]["initial_fallback_layers"] == ["lm_head", "embed_tokens"]
        assert config.raw_config["disable_names"] == ["lm_head"]


class TestEvaluation:
    def test_defaults_with_chat_template(self, tmp_path, monkeypatch):
        datasets = {"ceval": {"target_accuracy": 70.0}}
        config = _load(tmp_path, monkeypatch, {"evaluation_datasets": datasets})
        evaluation = config.raw_config["evaluation"]
        aisbench = evaluation["aisbench"]

        assert evaluation["tolerance_ratio"] == 1.0
        assert evaluation["datasets"] == datasets
        assert evaluation["disable_qwen_thinking"] is False
        assert aisbench["binary"] == "ais_bench"
        assert aisbench["mode"] == "all"
        assert aisbench["timeout"] == 7200
        assert aisbench["retry"] == 2
        assert aisbench["max_out_len"] == 512
        assert aisbench["generation_kwargs"] == global_args.DEFAULT_GENERATION_KWARGS
        assert aisbench["model_config"] == {
            "base_name": "vllm_api_general_chat",
            "abbr": "vllm-api-general-chat",
            "type": "VLLMCustomAPIChat",
            "attr": "service",
            "subdir": "vllm_api",
            "name_suffix": "auto",
            "directory": None,
            "use_chat_template": True,
        }
        # ais_bench 的日志目录与结果目录沿用 workspace 下的解析结果
        assert aisbench["log_dir"] == config.raw_config["workspace"]["aisbench_log_dir"]
        assert aisbench["work_dir"] == config.raw_config["workspace"]["aisbench_work_dir"]

    def test_datasets_key_is_accepted_as_alias(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {"datasets": {"boolq": {"target": 0.8}}})

        assert config.raw_config["evaluation"]["datasets"] == {"boolq": {"target": 0.8}}

    def test_missing_datasets_become_empty_dict(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch)

        assert config.raw_config["evaluation"]["datasets"] == {}

    def test_without_chat_template(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {"aisbench_use_chat_template": False})
        model_config = config.raw_config["evaluation"]["aisbench"]["model_config"]

        assert model_config["base_name"] == "vllm_api_general"
        assert model_config["abbr"] == "vllm-api-general"
        assert model_config["type"] == "VLLMCustomAPI"
        assert model_config["use_chat_template"] is False

    def test_generation_kwargs_are_merged_without_mutating_defaults(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {"aisbench_generation_kwargs": {"temperature": 0.1}})

        generation = config.raw_config["evaluation"]["aisbench"]["generation_kwargs"]
        assert generation["temperature"] == 0.1
        assert generation["top_k"] == global_args.DEFAULT_GENERATION_KWARGS["top_k"]
        assert global_args.DEFAULT_GENERATION_KWARGS["temperature"] == 0.5

    def test_aisbench_overrides(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {
            "evaluation_tolerance_ratio": 0.5,
            "aisbench_timeout": 600,
            "aisbench_retry": 0,
            "aisbench_model_name_suffix": "trial 1",
            "aisbench_host_ip": "127.0.0.1",
            "aisbench_host_port": 9000,
            "aisbench_pred_postprocessor": None,
            "aisbench_extra_args": "--debug",
            "aisbench_cleanup_model_config": False,
        })
        aisbench = config.raw_config["evaluation"]["aisbench"]

        assert config.raw_config["evaluation"]["tolerance_ratio"] == 0.5
        assert aisbench["timeout"] == 600
        assert aisbench["retry"] == 0
        assert aisbench["model_config"]["name_suffix"] == "trial 1"
        assert aisbench["host_ip"] == "127.0.0.1"
        assert aisbench["host_port"] == 9000
        assert aisbench["pred_postprocessor"] is None
        assert aisbench["extra_args"] == "--debug"
        assert aisbench["cleanup_model_config"] is False


class TestVllmServer:
    def test_server_defaults(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch)
        server = config.raw_config["vllm_server"]

        assert server["entrypoint"] == "vllm.entrypoints.openai.api_server"
        assert server["host"] == "localhost"
        assert server["port"] == 1234
        assert server["health_check_endpoint"] == "/v1/models"
        assert server["startup_timeout"] == 1800
        assert server["env_vars"] == {}
        # msmodelslim 量化产物由 vllm-ascend 的 ascend 量化插件加载
        assert server["args"]["quantization"] == "ascend"
        assert server["args"]["served-model-name"] == "model"
        assert server["args"]["tensor-parallel-size"] == 2

    def test_user_args_override_defaults(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {
            "vllm_args": {"tensor-parallel-size": 4, "served-model-name": "eq", "block-size": 128},
            "vllm_port": 8000,
            "vllm_env_vars": {"VLLM_USE_V1": "1"},
        })
        server = config.raw_config["vllm_server"]

        assert server["args"]["tensor-parallel-size"] == 4
        assert server["args"]["served-model-name"] == "eq"
        assert server["args"]["block-size"] == 128
        assert server["args"]["max-model-len"] == 8192
        assert server["port"] == 8000
        assert server["env_vars"] == {"VLLM_USE_V1": "1"}
        # 用户没有改默认字典本身
        assert global_args.DEFAULT_VLLM_ARGS["tensor-parallel-size"] == 2
        assert "quantization" not in global_args.DEFAULT_VLLM_ARGS

    def test_served_model_name_option(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {"vllm_served_model_name": "eq-model"})

        assert config.raw_config["vllm_server"]["args"]["served-model-name"] == "eq-model"


class TestAqt:
    def test_aqt_defaults(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch)
        aqt = config.raw_config["aqt"]

        assert aqt["sensitivity_metric"] == "mse"
        assert aqt["sensitivity_method"] == "mse"
        assert aqt["results_dir"] == config.raw_config["workspace"]["aqt_results_dir"]
        assert aqt["omp_num_threads"] == 32
        assert aqt["ascend_visible_devices"] == "0"
        assert aqt["quant_samples_num"] == 128
        assert aqt["quant_context_length"] == 4096
        assert aqt["initial_budget_mb"] == 2500
        assert aqt["budget_step_mb"] == 500
        assert aqt["budget_step_down_mb"] == 250
        assert aqt["min_budget_mb"] == 0
        assert aqt["max_budget_mb"] == 12000

    def test_mo_defaults(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch)
        aqt = config.raw_config["aqt"]

        assert aqt["mo_method"] == "aumann_shapley"
        assert aqt["mo_search_space"] == ""
        assert aqt["mo_npu_type"] == ""
        assert aqt["mo_effective_bits"] == 6.0
        assert aqt["mo_effective_bits_step"] == 0.5
        assert aqt["mo_effective_bits_max"] == 16.0
        assert aqt["mo_num_path_nodes"] == 2
        assert aqt["mo_num_score_steps"] == 0
        assert aqt["mo_batch_size"] == 1
        # mo_device / mo_visible_devices 未单独配置时跟随量化侧的配置
        assert aqt["mo_device"] == "npu"
        assert aqt["mo_visible_devices"] == "0"

    def test_mo_overrides(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {
            "aqt_sensitivity_method": "aumann_shapley",
            "quantization_device": "cpu",
            "aqt_mo_device": "npu:1",
            "aqt_ascend_visible_devices": "2,3",
            "aqt_mo_visible_devices": "6,7",
            "aqt_mo_effective_bits": 4.0,
            "aqt_mo_num_path_nodes": 4,
            "aqt_quant_data_path": "/data/calib.jsonl",
        })
        aqt = config.raw_config["aqt"]

        assert aqt["sensitivity_method"] == "aumann_shapley"
        assert aqt["mo_device"] == "npu:1"
        assert aqt["mo_visible_devices"] == "6,7"
        assert aqt["mo_effective_bits"] == 4.0
        assert aqt["mo_num_path_nodes"] == 4
        assert aqt["quant_data_path"] == "/data/calib.jsonl"

    def test_mo_device_follows_quantization_device(self, tmp_path, monkeypatch):
        config = _load(tmp_path, monkeypatch, {"quantization_device": "cpu"})
        aqt = config.raw_config["aqt"]

        assert aqt["mo_device"] == "cpu"
        assert aqt["mo_visible_devices"] == aqt["ascend_visible_devices"]


class TestGlobalAccessors:
    def test_set_global_args_then_get_config(self, tmp_path, monkeypatch):
        _write_config(tmp_path, monkeypatch)
        monkeypatch.setattr(global_args, "_GLOBAL_CONFIG", None)

        assert global_args.get_config() is None
        global_args.set_global_args()

        assert global_args.get_config() is global_args._GLOBAL_CONFIG
        assert global_args.get_config().raw_config["quantization_tool"] == "msmodelslim"

    def test_user_config_is_kept_unmodified(self, tmp_path, monkeypatch):
        written = _write_config(tmp_path, monkeypatch, {"aqt_sensitivity_metric": "kl_div"})
        config = GlobalConfig()

        assert config.user_config == written
        assert config.raw_config is not config.user_config
        assert config.raw_config["aqt"]["sensitivity_metric"] == "kl_div"


class TestShippedConfigFiles:
    """仓库自带的配置模板与各模型配置都必须能通过归一化。"""

    @pytest.mark.parametrize(
        "config_file",
        sorted(glob.glob(os.path.join(global_args.__file__, "..", "..", "..", "config", "**", "*.yaml"))),
        ids=lambda p: os.path.relpath(p, os.path.join(global_args.__file__, "..", "..", "..", "config")),
    )
    def test_shipped_yaml_normalizes(self, config_file, tmp_path, monkeypatch):
        # 配置文件里的 workspace_base_dir 是 NPU 机器上的路径，用环境变量把它指到临时目录，避免在本机建目录
        monkeypatch.setenv(paths.ENV_WORKSPACE_BASE_DIR, str(tmp_path / "ws"))
        with open(config_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        normalized = GlobalConfig.__new__(GlobalConfig)._normalize_config(cfg)

        assert normalized["base_model_path"] == cfg["base_model_path"]
        assert normalized["workspace"]["base_dir"] == str(tmp_path / "ws")
        assert normalized["quantization_tool"] in global_args.SUPPORTED_QUANTIZATION_TOOLS
        assert normalized["aqt"]["sensitivity_method"] in ("mse", "aumann_shapley")
