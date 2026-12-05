# -*- coding: utf-8 -*-
"""
工作区路径解析（2026-12-04）

目标：一次任务的全部产物（日志、敏感度结果、评测输出、运行时文件）都落在
config.yaml 的 workspace_base_dir 下，不再散落在 main.py 所在的 EquiQuant 目录里。

背景：以下路径原来都不是按 workspace_base_dir 解析的
  - 主日志 workspace/equiquant_run.log、aqt_results_dir、aisbench_log_dir 写的是相对路径，
    相对的是启动 main.py 时的当前目录（EquiQuant 目录）；
  - ais_bench 的 outputs/、tmp/ 和 vLLM-Ascend 的 runtime/ 是这两个工具按各自进程的
    当前工作目录创建的，EquiQuant 代码里没有对应的配置项。

解析规则（三类路径一致）：
  1. 先取环境变量；取不到，或者取到的值不可用（为空、含非法字符、已存在但不是目录）时告警；
  2. 再取 config.yaml 中配置的值：相对路径按 workspace_base_dir 解析，绝对路径原样使用；
  3. 都没有时用 <workspace_base_dir>/<默认目录名>。

环境变量（可在启动 main.py 前导出，优先级高于 config.yaml）：
  EQ_WORKSPACE_BASE_DIR   工作区根目录
  EQ_MAIN_LOG_FILE        主日志文件
  EQ_AISBENCH_LOG_DIR     ais_bench 命令行输出日志目录
  EQ_AISBENCH_WORK_DIR    ais_bench 评测结果目录（--work-dir）
  EQ_AQT_RESULTS_DIR      AQT 敏感度分析结果目录

main.py 启动时会先调用 bootstrap_workspace_env()：只读 config.yaml 的 workspace_base_dir，
写入 EQ_WORKSPACE_BASE_DIR。这样之后被导入的 logger 以及所有子进程（python -m src.aqt.launch 等）
都能拿到同一个工作区根目录。

本模块不导入项目的 logger（logger 导入本模块，反过来会循环导入），统一用同名 logging logger。
"""
import logging
import os

ENV_WORKSPACE_BASE_DIR = "EQ_WORKSPACE_BASE_DIR"
ENV_MAIN_LOG_FILE = "EQ_MAIN_LOG_FILE"
ENV_AISBENCH_LOG_DIR = "EQ_AISBENCH_LOG_DIR"
ENV_AISBENCH_WORK_DIR = "EQ_AISBENCH_WORK_DIR"
ENV_AQT_RESULTS_DIR = "EQ_AQT_RESULTS_DIR"

# workspace_base_dir 下由本模块管理的目录
DEFAULT_LOGS_DIR_NAME = "logs"
DEFAULT_MAIN_LOG_NAME = "equiquant_run.log"
DEFAULT_AISBENCH_LOG_DIR_NAME = "aisbench_logs"
DEFAULT_AISBENCH_WORK_DIR_NAME = "aisbench_outputs"
DEFAULT_AQT_RESULTS_DIR_NAME = "aqt_results"

# 环境变量不可用、config.yaml 也没配置时，保持原来的相对路径行为
ORIGINAL_MAIN_LOG_FILE = os.path.join("workspace", DEFAULT_MAIN_LOG_NAME)
ORIGINAL_BASE_DIR_NAME = "workspace"

_LOG = logging.getLogger("EquiQuant")


def normalize_path(path):
    """展开 ~ 和环境变量后转成绝对路径。相对路径按当前工作目录（启动 main.py 的目录）解析。"""
    text = os.path.expandvars(os.path.expanduser(str(path).strip()))
    return os.path.abspath(text)


def is_under(path, base_dir):
    """path 是否位于 base_dir 目录之下（两者都是目录路径时使用）。"""
    try:
        return os.path.commonpath([os.path.abspath(path), os.path.abspath(base_dir)]) == os.path.abspath(base_dir)
    except ValueError:
        # Windows 下不同盘符
        return False


def _invalid_reason(value, kind):
    """返回值不可用的原因；可用时返回 None。kind="dir" 表示目录路径，"file" 表示文件路径。"""
    if value is None:
        return None
    text = str(value)
    if not text.strip():
        return "值为空"
    if "\x00" in text:
        return "值含非法字符"
    try:
        full = normalize_path(text)
    except Exception as exc:  # noqa: BLE001 - 路径解析的任何异常都视为不可用
        return f"无法解析（{exc}）"
    if kind == "dir":
        if os.path.exists(full) and not os.path.isdir(full):
            return "已存在但不是目录"
    else:
        if os.path.isdir(full):
            return "是一个目录"
        parent = os.path.dirname(full)
        if os.path.exists(parent) and not os.path.isdir(parent):
            return "上级路径不是目录"
    return None


def env_path(env_key, kind="dir"):
    """从环境变量取路径。未设置返回 None；设置了但不可用时告警并返回 None。"""
    raw = os.environ.get(env_key)
    if raw is None:
        return None
    reason = _invalid_reason(raw, kind)
    if reason:
        _LOG.warning(
            f"环境变量 {env_key}={raw!r} 不可用（{reason}），改用 config.yaml 中的值或默认路径。"
        )
        return None
    return normalize_path(raw)


def join_base_dir(base_dir, value):
    """config.yaml 里的路径：相对路径按 base_dir 解析，绝对路径原样使用。返回绝对路径。"""
    text = str(value).strip()
    if os.path.isabs(text):
        return normalize_path(text)
    return normalize_path(os.path.join(base_dir, text))


def resolve_workspace_base_dir(cfg_value):
    """
    解析工作区根目录：环境变量 EQ_WORKSPACE_BASE_DIR -> config.yaml 的 workspace_base_dir -> "workspace"。
    config.yaml 里写相对路径时仍按启动目录解析（与原来一致），所以 workspace_base_dir: "workspace"
    表示 EquiQuant 目录下的 workspace/。解析结果会写回环境变量，供子进程使用。
    """
    base_dir = env_path(ENV_WORKSPACE_BASE_DIR)
    if base_dir is not None:
        return base_dir

    if cfg_value is not None and str(cfg_value).strip():
        base_dir = normalize_path(cfg_value)
    else:
        base_dir = normalize_path(ORIGINAL_BASE_DIR_NAME)
    os.makedirs(base_dir, exist_ok=True)
    os.environ[ENV_WORKSPACE_BASE_DIR] = base_dir
    return base_dir


def resolve_workspace_dir(cfg_value, env_key, default_name, base_dir, label):
    """
    解析 workspace_base_dir 下的一个目录：环境变量 -> config.yaml 的值 -> <base_dir>/<default_name>。
    解析结果写回环境变量 env_key。不创建目录，由使用方在写入时创建。
    """
    base_dir = os.path.abspath(base_dir)
    path = env_path(env_key)
    source = f"环境变量 {env_key}"
    if path is None:
        if cfg_value is not None and str(cfg_value).strip():
            path = join_base_dir(base_dir, cfg_value)
            source = f"config.yaml 的 {label}"
        else:
            path = os.path.join(base_dir, default_name)
            source = "默认值"
    if not is_under(path, base_dir):
        _LOG.warning(
            f"{label} 不在 workspace_base_dir 下：{path}（workspace_base_dir={base_dir}）。"
            f"如需统一管理，请把 {label} 改成相对路径。"
        )
    os.environ[env_key] = path
    _LOG.info(f"[workspace] {label} = {path}（来源：{source}）")
    return path


def default_main_log_file():
    """
    主日志文件的默认路径：环境变量 EQ_MAIN_LOG_FILE -> <EQ_WORKSPACE_BASE_DIR>/logs/equiquant_run.log
    -> 原来的 workspace/equiquant_run.log（按启动目录解析）。
    logger 在模块导入时就要确定日志路径，早于 config.yaml 的完整解析，所以这里只读环境变量。
    """
    path = env_path(ENV_MAIN_LOG_FILE, kind="file")
    if path is not None:
        return path
    base_dir = env_path(ENV_WORKSPACE_BASE_DIR)
    if base_dir is not None:
        return os.path.join(base_dir, DEFAULT_LOGS_DIR_NAME, DEFAULT_MAIN_LOG_NAME)
    return ORIGINAL_MAIN_LOG_FILE


def bootstrap_workspace_env(config_path="config/config.yaml"):
    """
    main.py 的第一步：读取 config.yaml 的 workspace_base_dir，解析后写入 EQ_WORKSPACE_BASE_DIR。

    这一步必须早于任何导入 logger 的模块（logger 在导入时就创建日志文件）以及所有子进程。
    返回工作区根目录；根目录无法创建时返回 None，并清除环境变量，让后续路径回到原来的相对路径行为。

    此时项目的 logger 还不可用，提示信息直接打印到标准输出。
    """
    cfg_value = None
    if os.path.exists(config_path):
        try:
            import yaml

            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            cfg_value = cfg.get("workspace_base_dir")
        except Exception as exc:  # noqa: BLE001 - 配置读不出来时按未配置处理，完整解析留给 GlobalConfig
            print(f"[workspace][WARN] 读取 {config_path} 失败：{exc}", flush=True)
    else:
        print(f"[workspace][WARN] 未找到 {config_path}，workspace_base_dir 使用默认值", flush=True)

    base_dir = env_path(ENV_WORKSPACE_BASE_DIR)
    source = f"环境变量 {ENV_WORKSPACE_BASE_DIR}"
    if base_dir is None:
        if cfg_value is not None and str(cfg_value).strip():
            base_dir = normalize_path(cfg_value)
            source = "config.yaml"
        else:
            base_dir = normalize_path(ORIGINAL_BASE_DIR_NAME)
            source = "默认值"

    try:
        os.makedirs(base_dir, exist_ok=True)
    except OSError as exc:
        print(
            f"[workspace][WARN] 无法创建 workspace_base_dir：{base_dir}（{exc}），"
            f"日志等路径退回原来的相对路径。",
            flush=True,
        )
        os.environ.pop(ENV_WORKSPACE_BASE_DIR, None)
        return None

    os.environ[ENV_WORKSPACE_BASE_DIR] = base_dir
    print(f"[workspace] workspace_base_dir = {base_dir}（来源：{source}）", flush=True)
    return base_dir


def child_process_cwd():
    """
    vLLM、ais_bench 等子进程的工作目录。这两个工具会把 runtime/、outputs/、tmp/ 建在各自的
    工作目录下，所以统一指到 workspace_base_dir；取不到时返回 None，表示沿用父进程的工作目录。
    """
    base_dir = env_path(ENV_WORKSPACE_BASE_DIR)
    if base_dir is None:
        _LOG.warning(
            "未解析到 workspace_base_dir，vLLM / ais_bench 子进程沿用当前工作目录，"
            "其 runtime/、outputs/、tmp/ 会建在启动目录下。"
        )
        return None
    return base_dir
