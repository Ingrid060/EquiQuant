# -*- coding: utf-8 -*-
"""EquiQuant 单元测试的公共夹具。

运行方式（在仓库根目录下执行）：

    python -m pytest test -v

本目录的测试只覆盖不依赖 NPU / 大模型 / 外部工具的逻辑，外部进程
（msmodelslim、vLLM、ais_bench、Model Optimizer 等）一律用假对象替身。
"""
import importlib.util
import logging
import os
import shutil
import sys
import tempfile
import time
import types

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# src.utils.logger 在被导入时就创建主日志文件（路径在 import 时确定），
# 所以必须在任何 `import src...` 之前把日志路径指到临时目录，
# 否则测试会在仓库里留下 workspace/equiquant_run.log。
_LOG_DIR = tempfile.mkdtemp(prefix="equiquant_test_")
os.environ["EQ_MAIN_LOG_FILE"] = os.path.join(_LOG_DIR, "logs", "equiquant_test.log")

# 让测试文件可以直接 `import src...`（无论用 `pytest test` 还是 `python -m pytest test` 启动）
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _install_torch_stub():
    """torch 缺失时安装最小桩模块。

    src.aqt.sensitivity 在模块顶层 import torch / torch_npu，而
    QuantLayerConfigManager、launch.py 只用到它里面的纯 Python 函数
    （层名分组、模式匹配）。为了这部分逻辑的测试能在没有 torch 的开发机上运行，
    这里只在 torch 不可导入时提供占位模块；环境中装了 torch 时不做任何改动。
    """
    if importlib.util.find_spec("torch") is not None:
        return
    torch = types.ModuleType("torch")
    torch.__version__ = "0.0.0-stub"
    nn = types.ModuleType("torch.nn")
    nn.functional = types.ModuleType("torch.nn.functional")
    torch.nn = nn
    torch_npu = types.ModuleType("torch_npu")
    torch_npu.npu = types.SimpleNamespace(
        is_available=lambda: False,
        synchronize=lambda: None,
        empty_cache=lambda: None,
    )
    # 真实的 torch_npu 被 import 时会把自己的 npu 模块注册为 torch.npu
    torch.npu = torch_npu.npu
    for name, module in (
        ("torch", torch),
        ("torch.nn", nn),
        ("torch.nn.functional", nn.functional),
        ("torch_npu", torch_npu),
    ):
        sys.modules[name] = module


_install_torch_stub()


EQ_ENV_KEYS = (
    "EQ_WORKSPACE_BASE_DIR",
    "EQ_MAIN_LOG_FILE",
    "EQ_AISBENCH_LOG_DIR",
    "EQ_AISBENCH_WORK_DIR",
    "EQ_AQT_RESULTS_DIR",
)


@pytest.fixture(autouse=True)
def clean_eq_env(monkeypatch):
    """每个用例开始前清掉 EQ_* 环境变量。

    paths.py 的解析函数会把结果写回 os.environ，不清掉的话会在用例之间串扰。
    monkeypatch 会在用例结束后恢复原值。
    """
    for key in EQ_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    yield


@pytest.fixture(autouse=True)
def forbid_real_subprocess_and_sleep(monkeypatch):
    """禁止用例真实拉起子进程、真实休眠。

    ShellRunner / VllmServer 直接调用 subprocess.Popen，在装了 msmodelslim、
    vLLM 的机器上，漏掉 mock 的用例会真的启动量化或推理服务。
    需要模拟子进程的用例自行再用 monkeypatch 覆盖 subprocess.Popen。
    """

    def _forbidden(*args, **kwargs):
        raise AssertionError(
            "用例试图创建真实子进程，请在用例里 mock ShellRunner.run_cmd / subprocess.Popen"
        )

    monkeypatch.setattr("subprocess.Popen", _forbidden)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    yield


@pytest.fixture
def eq_log(caplog):
    """捕获项目 logger 的日志记录。

    项目 logger（名字 "EquiQuant"）设置了 propagate=False，pytest 的 caplog
    默认收不到；这里临时打开 propagate，用完后恢复。
    """
    project_logger = logging.getLogger("EquiQuant")
    old_propagate = project_logger.propagate
    project_logger.propagate = True
    caplog.set_level(logging.DEBUG, logger="EquiQuant")
    yield caplog
    project_logger.propagate = old_propagate


def pytest_sessionfinish(session, exitstatus):
    """关闭项目 logger 的文件句柄并删除临时日志目录（Windows 下文件被占用时无法删除）。"""
    project_logger = logging.getLogger("EquiQuant")
    for handler in list(project_logger.handlers):
        handler.close()
        project_logger.removeHandler(handler)
    shutil.rmtree(_LOG_DIR, ignore_errors=True)
