# -*- coding: utf-8 -*-
"""src/modules/server.py 的单元测试：vLLM 命令拼装、版本相关参数过滤、启动/停止与健康检查。"""
import os
import subprocess
import types

import pytest
import requests

from src.modules import server as server_module
from src.modules.server import (
    VllmServer,
    _detect_vllm_ascend_version,
    _filter_additional_config,
    _version_ge,
)


ADDITIONAL_CONFIG = {"ascend_scheduler_config": {"enabled": False}, "enable_cpu_binding": True}


def server_config(**overrides):
    config = {
        "entrypoint": "vllm.entrypoints.openai.api_server",
        "env_vars": {},
        "host": "localhost",
        "port": 1234,
        "health_check_endpoint": "/v1/models",
        "startup_timeout": 1800,
        "args": {
            "trust-remote-code": True,
            "enable-prefix-caching": False,
            "tp": 2,
            "served-model-name": "model",
        },
    }
    config.update(overrides)
    return config


def make_server(tmp_path, monkeypatch, config=None, model_path="models/qwen", cwd=None, vllm_version="0.10.0"):
    # 版本探测会 spawn 子进程，这里按用例需要固定 vllm-ascend 的版本
    monkeypatch.setattr(server_module, "_vllm_version_cache", vllm_version)
    return VllmServer(
        model_path=model_path,
        server_config=config or server_config(),
        log_file_path=str(tmp_path / "vllm_server.log"),
        cwd=cwd,
    )


class TestVersionHelpers:
    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [
            ("0.30.0", "0.30.0", True),
            ("0.32.0rc1", "0.30.0", True),
            ("0.10.1", "0.30.0", False),
            ("0.9.0", "0.10.0", False),
            ("1.0", "0.99.99", True),
            ("0.0.0", "0.0.0", True),
            ("0.abc.1", "0.0.1", True),   # 非数字段按 0 处理
        ],
    )
    def test_version_ge(self, a, b, expected):
        assert _version_ge(a, b) is expected

    @pytest.mark.parametrize(
        ("stdout", "expected"),
        [
            ("0.10.1\n", "0.10.1"),
            ("[ERROR] ERR99999 noise\n0.32.0rc1\n", "0.32.0rc1"),   # 跳过 torch_npu / CANN 的噪声行
            ("", "0.0.0"),
            ("no version here", "0.0.0"),
        ],
    )
    def test_detect_version_parses_stdout(self, monkeypatch, stdout, expected):
        runs = []
        monkeypatch.setattr(server_module, "_vllm_version_cache", None)
        monkeypatch.setattr(subprocess, "run", lambda *a, **kw: runs.append((a, kw)) or types.SimpleNamespace(stdout=stdout))

        assert _detect_vllm_ascend_version() == expected
        # 探测失败或成功都只 spawn 一次子进程，之后走缓存
        assert _detect_vllm_ascend_version() == expected
        assert len(runs) == 1
        assert runs[0][1]["timeout"] == 10

    def test_detect_version_returns_zero_on_exception(self, monkeypatch):
        monkeypatch.setattr(server_module, "_vllm_version_cache", None)

        def boom(*a, **kw):
            raise OSError("python not found")

        monkeypatch.setattr(subprocess, "run", boom)

        assert _detect_vllm_ascend_version() == "0.0.0"


class TestFilterAdditionalConfig:
    def test_removed_key_is_kept_on_old_versions(self, monkeypatch):
        monkeypatch.setattr(server_module, "_vllm_version_cache", "0.10.0")

        assert _filter_additional_config(ADDITIONAL_CONFIG) == ADDITIONAL_CONFIG

    def test_removed_key_is_dropped_on_new_versions(self, monkeypatch, eq_log):
        monkeypatch.setattr(server_module, "_vllm_version_cache", "0.30.0")

        assert _filter_additional_config(ADDITIONAL_CONFIG) == {"enable_cpu_binding": True}
        assert any("removing 'ascend_scheduler_config'" in r.getMessage() for r in eq_log.records)

    def test_input_is_not_mutated(self, monkeypatch):
        monkeypatch.setattr(server_module, "_vllm_version_cache", "0.30.0")
        original = dict(ADDITIONAL_CONFIG)

        _filter_additional_config(ADDITIONAL_CONFIG)

        assert ADDITIONAL_CONFIG == original

    def test_non_dict_is_returned_as_is(self, monkeypatch):
        monkeypatch.setattr(server_module, "_vllm_version_cache", "0.30.0")

        assert _filter_additional_config(None) is None
        assert _filter_additional_config("x") == "x"


class TestBuildCommand:
    def test_core_arguments(self, tmp_path, monkeypatch):
        server = make_server(tmp_path, monkeypatch)

        assert server.cmd == (
            "python -m vllm.entrypoints.openai.api_server "
            "--model models/qwen --port 1234 --trust-remote-code --tp 2 --served-model-name model"
        )
        assert server.health_check_url == "http://localhost:1234/v1/models"
        assert server.startup_timeout == 1800

    def test_env_vars_are_exported_first(self, tmp_path, monkeypatch):
        config = server_config(env_vars={"VLLM_USE_V1": "1", "ASCEND_RT_VISIBLE_DEVICES": "6,7", "NOTE": "a b"})

        server = make_server(tmp_path, monkeypatch, config)

        assert server.cmd == (
            "export VLLM_USE_V1=1; export ASCEND_RT_VISIBLE_DEVICES=6,7; export NOTE='a b'; "
            "python -m vllm.entrypoints.openai.api_server "
            "--model models/qwen --port 1234 --trust-remote-code --tp 2 --served-model-name model"
        )

    def test_argument_types(self, tmp_path, monkeypatch):
        config = server_config(args={
            "trust-remote-code": True,          # True  → 开关
            "enable-prefix-caching": False,     # False → 忽略
            "gpu-memory-utilization": None,     # None  → 忽略
            "tp": 2,                            # 数字
            "max-model-len": 8192,
            "dtype": "bfloat16",                # 字符串
            "served-model-name": "model",
        })

        server = make_server(tmp_path, monkeypatch, config)

        assert server.cmd == (
            "python -m vllm.entrypoints.openai.api_server "
            "--model models/qwen --port 1234 --trust-remote-code --tp 2 --max-model-len 8192 "
            "--dtype bfloat16 --served-model-name model"
        )

    def test_dict_argument_is_serialized_as_compact_json(self, tmp_path, monkeypatch):
        config = server_config(args={"served-model-name": "model", "additional-config": ADDITIONAL_CONFIG})

        server = make_server(tmp_path, monkeypatch, config)

        assert server.cmd.endswith(
            "--served-model-name model "
            "--additional-config='{\"ascend_scheduler_config\":{\"enabled\":false},\"enable_cpu_binding\":true}'"
        )

    def test_additional_config_is_filtered_by_version(self, tmp_path, monkeypatch):
        config = server_config(args={"served-model-name": "model", "additional-config": ADDITIONAL_CONFIG})

        server = make_server(tmp_path, monkeypatch, config, vllm_version="0.30.0")

        assert server.cmd.endswith("--additional-config='{\"enable_cpu_binding\":true}'")

    def test_additional_config_that_filters_to_empty_is_omitted(self, tmp_path, monkeypatch):
        config = server_config(args={"served-model-name": "model", "additional-config": {"ascend_scheduler_config": {}}})

        server = make_server(tmp_path, monkeypatch, config, vllm_version="0.30.0")

        assert "additional-config" not in server.cmd

    def test_model_path_is_shell_quoted(self, tmp_path, monkeypatch):
        server = make_server(tmp_path, monkeypatch, model_path="/tmp/models/my model")

        assert "--model '/tmp/models/my model'" in server.cmd

    def test_subprocess_working_directory(self, tmp_path, monkeypatch, eq_log):
        server = make_server(tmp_path, monkeypatch, cwd=str(tmp_path))
        assert server.process.cwd == str(tmp_path)

        server = make_server(tmp_path, monkeypatch, cwd=str(tmp_path / "no_such_dir"))
        assert server.process.cwd is None
        assert any("is not a directory" in r.getMessage() for r in eq_log.records)


class FakeAsyncProcess:
    def __init__(self, cmd, log_file, cwd=None):
        self.cmd = cmd
        self.cwd = cwd
        self.process = None
        self.starts = 0
        self.stops = 0

    def start(self):
        self.starts += 1
        self.process = types.SimpleNamespace(pid=4321, poll=lambda: None)

    def stop(self):
        self.stops += 1
        self.process = None


@pytest.fixture
def fake_process_class(monkeypatch):
    monkeypatch.setattr(server_module, "AsyncProcess", FakeAsyncProcess)
    return FakeAsyncProcess


def _response(status_code):
    return types.SimpleNamespace(status_code=status_code)


class TestStartStop:
    def test_start_launches_the_process_and_waits_for_ready(self, tmp_path, monkeypatch, fake_process_class):
        server = make_server(tmp_path, monkeypatch)
        waits = []
        monkeypatch.setattr(server, "_wait_for_ready", lambda: waits.append(1) or True)

        assert server.start() is True

        assert server.process.starts == 1
        assert waits == [1]

    def test_start_retries_twice_when_server_never_becomes_ready(self, tmp_path, monkeypatch, fake_process_class, eq_log):
        server = make_server(tmp_path, monkeypatch)
        monkeypatch.setattr(server, "_wait_for_ready", lambda: False)
        sleeps = []
        monkeypatch.setattr(server_module.time, "sleep", lambda seconds: sleeps.append(seconds))

        assert server.start() is False

        assert server.process.starts == 3          # 1 次启动 + 2 次重试
        assert server.process.stops == 3           # 每次失败后都清理僵尸进程
        assert sleeps == [30, 30]
        assert any("failed to start" in r.getMessage() for r in eq_log.records)

    def test_start_succeeds_on_retry(self, tmp_path, monkeypatch, fake_process_class):
        server = make_server(tmp_path, monkeypatch)
        outcomes = iter([False, True])
        monkeypatch.setattr(server, "_wait_for_ready", lambda: next(outcomes))

        assert server.start() is True

        assert server.process.starts == 2
        assert server.process.stops == 1

    def test_start_clears_compile_cache_and_warns_about_hccl_rootinfo(
        self, tmp_path, monkeypatch, fake_process_class, eq_log
    ):
        cache_dir = tmp_path / ".cache" / "vllm" / "torch_compile_cache"
        cache_dir.mkdir(parents=True)
        (cache_dir / "stub.bin").write_bytes(b"x")
        monkeypatch.setattr(os.path, "expanduser", lambda path: str(tmp_path))
        server = make_server(tmp_path, monkeypatch)
        monkeypatch.setattr(server, "_wait_for_ready", lambda: True)

        server.start()

        assert not cache_dir.exists()
        assert any("Cleared vLLM compile cache" in r.getMessage() for r in eq_log.records)
        # 本机（Windows）没有 /etc/hccl_rootinfo.json，只告警不中断
        assert any("hccl_rootinfo.json" in r.getMessage() and r.levelname == "WARNING" for r in eq_log.records)

    def test_stop_delegates_to_the_async_process(self, tmp_path, monkeypatch, fake_process_class):
        server = make_server(tmp_path, monkeypatch)
        server.process.start()

        server.stop()

        assert server.process.stops == 1
        assert server.process.process is None


class TestWaitForReady:
    # 假时钟每读一次前进 3 秒：startup_timeout=10 时最多轮询 3 次（第 4 次读时钟已到 12 秒）
    CLOCK_STEP = 3

    def _server_with_clock(self, tmp_path, monkeypatch, responses):
        server = make_server(tmp_path, monkeypatch, config=server_config(startup_timeout=10))
        ticks = iter(range(0, 10**6, self.CLOCK_STEP))
        sleeps = []
        # requests.get 自带 timeout 参数，这里把它记成一次 3 秒的等待
        monkeypatch.setattr(
            server_module, "time",
            types.SimpleNamespace(time=lambda: next(ticks), sleep=sleeps.append),
        )
        gets = []
        responses = iter(responses)

        def fake_get(url, timeout=None):
            gets.append(url)
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            return response

        monkeypatch.setattr(server_module.requests, "get", fake_get)
        return server, gets, sleeps

    def test_returns_true_on_http_200(self, tmp_path, monkeypatch):
        server, gets, sleeps = self._server_with_clock(tmp_path, monkeypatch, [_response(200)])

        assert server._wait_for_ready() is True
        assert gets == ["http://localhost:1234/v1/models"]
        assert sleeps == []            # 就绪后立即返回，不再等待

    def test_connection_errors_are_ignored_until_the_port_opens(self, tmp_path, monkeypatch):
        server, gets, sleeps = self._server_with_clock(
            tmp_path, monkeypatch, [requests.ConnectionError("refused"), _response(200)]
        )

        assert server._wait_for_ready() is True
        assert len(gets) == 2
        assert sleeps == [5]

    def test_other_http_errors_keep_polling(self, tmp_path, monkeypatch, eq_log):
        server, gets, _ = self._server_with_clock(
            tmp_path, monkeypatch, [requests.HTTPError("500"), _response(200)]
        )

        assert server._wait_for_ready() is True
        assert len(gets) == 2
        assert any("Health check received non-connection error" in r.getMessage() for r in eq_log.records)

    def test_gives_up_after_startup_timeout(self, tmp_path, monkeypatch, eq_log):
        server, gets, sleeps = self._server_with_clock(
            tmp_path, monkeypatch, [requests.ConnectionError("refused")] * 10
        )

        assert server._wait_for_ready() is False
        assert len(gets) == 3                 # 3 秒、6 秒、9 秒各请求一次，12 秒时超时退出
        assert sleeps == [5, 5, 5]
        assert any("timed out after 10 seconds" in r.getMessage() for r in eq_log.records)

    def test_crashed_process_stops_waiting_immediately(self, tmp_path, monkeypatch, eq_log):
        server, gets, sleeps = self._server_with_clock(tmp_path, monkeypatch, [_response(200)])
        server.process.process = types.SimpleNamespace(pid=4321, poll=lambda: 137)

        assert server._wait_for_ready() is False
        assert gets == []                     # 进程已退出，不再发健康检查请求
        assert sleeps == []
        assert any("PID 4321" in r.getMessage() and "code 137" in r.getMessage() for r in eq_log.records)

    def test_running_process_does_not_short_circuit(self, tmp_path, monkeypatch):
        server, gets, _ = self._server_with_clock(tmp_path, monkeypatch, [_response(200)])
        server.process.process = types.SimpleNamespace(pid=4321, poll=lambda: None)

        assert server._wait_for_ready() is True
        assert len(gets) == 1
