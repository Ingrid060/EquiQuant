import time
import requests
import json
import shlex
import shutil
import os
import re
import subprocess
from ..utils.shell import AsyncProcess
from ..utils.logger import logger


# vLLM-Ascend 0.30.0 的 VllmConfig 移除了 ascend_scheduler_config 字段。
# 此前版本（如 0.10.x）需要该字段。以下参数在传入 --additional-config JSON 时
# 需按版本剔除，否则高版本启动报错。
_VLLM_ASCEND_REMOVED_KEYS_BY_VERSION = {
    # key: 最低移除版本（含），低于此版本保留，>= 此版本剔除
    "ascend_scheduler_config": "0.30.0",
}

# 缓存版本检测结果，避免每次构建命令都 spawn 子进程
_vllm_version_cache = None

# vllm-ascend 0.32.0rc1 的包没有 __version__ 属性，此时回退到安装元数据里的版本号
_VLLM_ASCEND_VERSION_PROBE = (
    "import importlib.metadata as m\n"
    "try:\n"
    "    import vllm_ascend; print(vllm_ascend.__version__)\n"
    "except AttributeError:\n"
    "    print(m.version('vllm_ascend'))\n"
)


def _detect_vllm_ascend_version() -> str:
    """检测当前环境中 vllm-ascend 的版本号，返回如 '0.30.0'。检测失败返回 '0.0.0'。"""
    global _vllm_version_cache
    if _vllm_version_cache is not None:
        return _vllm_version_cache
    try:
        result = subprocess.run(
            ["python", "-c", _VLLM_ASCEND_VERSION_PROBE],
            capture_output=True, text=True, timeout=10,
        )
        # torch_npu / CANN 在 import 时会向 stdout 打印 "[ERROR] ... ERR99999 ..." 之类的噪声行，
        # 这里只取第一段形如 x.y.z 的版本号，避免噪声进入版本比较。
        match = re.search(r"\d+\.\d+\.\d+[A-Za-z0-9.]*", result.stdout or "")
        version = match.group(0) if match else "0.0.0"
    except Exception:
        version = "0.0.0"
    _vllm_version_cache = version
    logger.info(f"Detected vllm-ascend version: {version}")
    return version


def _version_ge(a: str, b: str) -> bool:
    """比较语义化版本号 a >= b。"""
    def parse(v):
        parts = []
        for p in v.split("."):
            try:
                parts.append(int(p))
            except ValueError:
                parts.append(0)
        return parts
    return parse(a) >= parse(b)


def _filter_additional_config(config: dict) -> dict:
    """根据 vllm-ascend 版本过滤 additional-config 中已移除的字段。"""
    if not isinstance(config, dict):
        return config
    version = _detect_vllm_ascend_version()
    filtered = dict(config)
    for key, removed_since in _VLLM_ASCEND_REMOVED_KEYS_BY_VERSION.items():
        if key in filtered and _version_ge(version, removed_since):
            logger.info(
                f"vllm-ascend {version} >= {removed_since}, "
                f"removing '{key}' from additional-config"
            )
            del filtered[key]
    return filtered


class VllmServer:
    """
    配置驱动的 VLLM-Ascend 服务器启动器。
    1. 从配置中构建环境变量 (env_vars)。
    2. 从配置中构建命令行参数 (args)，处理 bool, str, dict。
    3. 启动服务并等待其就绪 (health check)。
    4. 停止服务。
    """

    def __init__(self, model_path, server_config, log_file_path, cwd=None):
        """
        Args:
            model_path (str): (动态) 量化后模型的路径。
            server_config (dict): 来自 config.yaml['vllm_server'] 的配置。
            log_file_path (str): (动态) 本次运行的 vllm 日志文件路径。
            cwd (str): vLLM 子进程的工作目录（2026-12-04 新增，通常为 workspace_base_dir）。
                vLLM-Ascend 会把 runtime/ 建在工作目录下；传 None 时沿用当前工作目录（原来的行为）。
        """
        self.config = server_config
        self.model_path = model_path
        self.log_file = log_file_path

        # 构造健康检查 URL
        self.health_check_url = (
            f"http://{self.config['host']}:{self.config['port']}"
            f"{self.config['health_check_endpoint']}"
        )
        self.startup_timeout = self.config["startup_timeout"]

        # 构造完整的 shell 命令
        self.cmd = self._build_command()

        # 初始化异步进程管理器
        self.process = AsyncProcess(self.cmd, self.log_file, cwd=cwd)
        # 2026-12-04: vLLM-Ascend 按工作目录创建 runtime/，子进程工作目录指到 workspace_base_dir 下
        if self.process.cwd:
            logger.info(f"VLLM working directory: {self.process.cwd}")
        logger.debug(f"VLLM command constructed: {self.cmd}")

    def _build_env_prefix(self):
        """
        从 env_vars 配置构建 'export K1=V1; export K2=V2; ' 字符串。
        """
        env_vars = self.config.get("env_vars", {})
        if not env_vars:
            return ""

        parts = []
        for key, value in env_vars.items():
            # shlex.quote 确保值被正确转义，例如 "0.11.0"
            parts.append(f"export {key}={shlex.quote(str(value))};")
        return " ".join(parts) + " "  # 结尾的空格

    def _build_command(self):
        """
        构建完整的 python -m vllm... 命令，包括所有参数。
        """
        # 1. 环境变量
        env_prefix = self._build_env_prefix()

        # 2. Python 入口点
        entrypoint = self.config["entrypoint"]
        cmd_parts = [f"python -m {entrypoint}"]

        # 3. 添加动态/核心参数
        cmd_parts.append(f"--model {shlex.quote(self.model_path)}")
        cmd_parts.append(f"--port {self.config['port']}")

        # 4. 遍历配置中的 'args' 来构建其他参数
        for key, value in self.config.get("args", {}).items():
            if value is True:
                # e.g., trust-remote-code: true -> --trust-remote-code
                cmd_parts.append(f"--{key}")
            elif value is False or value is None:
                # e.g., enable-prefix-caching: false -> (被忽略)
                continue
            elif isinstance(value, dict):
                # e.g., additional-config: {...} -> --additional-config='{"...":...}'
                # 序列化为紧凑的 JSON, 并使用 shlex.quote 添加外层引号
                # additional-config 需按 vllm-ascend 版本过滤已移除的字段
                if key == "additional-config":
                    value = _filter_additional_config(value)
                    if not value:
                        continue  # 过滤后为空则不传
                json_str = json.dumps(value, separators=(",", ":"))
                cmd_parts.append(f"--{key}={shlex.quote(json_str)}")
            else:
                # e.g., tp: 2 -> --tp 2
                cmd_parts.append(f"--{key} {shlex.quote(str(value))}")

        full_command_str = " ".join(cmd_parts)
        # TODO: transformers 版本切换
        # 较新的 vllm vllm-ascend 一般使用 transformers==4.57.6
        # 添加代理参数
        # pip install transformers==4.57.6
        return env_prefix + full_command_str

    def _clear_vllm_compile_cache(self):
        """
        清理 vLLM AOT 编译缓存（torch_compile_cache）。
        vLLM-Ascend 的编译缓存 hash 因子只含 torch_npu_version/enable_npugraph_ex 等，
        不含量化配置。当量化配置变化（如 W4A8→W8A8 降级）后复用旧缓存会导致
        KeyError: 'weight_scale' 等权重 key 不匹配问题。每次启动前清理确保重新编译。
        """
        cache_dir = os.path.expanduser("~/.cache/vllm/torch_compile_cache")
        if os.path.exists(cache_dir):
            try:
                shutil.rmtree(cache_dir)
                logger.info(f"Cleared vLLM compile cache: {cache_dir}")
            except Exception as exc:
                logger.warning(f"Failed to clear vLLM compile cache: {exc}")

    def _warn_missing_hccl_rootinfo(self):
        """A5(Ascend 950) 节点检查：容器内缺少 /etc/hccl_rootinfo.json 时，HCCL 拿不到服务器
        网络层级信息（plog: ServerGetRootinfo ... ProcessLayer 3 failed），TP>=2 的 AllGather
        会退化到 sp_0 面的 TCP socket（::3f:300:...）建链，120s 超时（EI0006），vLLM 启动
        卡死直到 startup_timeout（30 分钟 x 3 次尝试）。该文件在宿主机
        /etc/hccl_rootinfo.json，需挂载（-v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro）
        或 docker cp 进容器。只告警不中断：单卡或其它拓扑的节点不一定需要该文件。
        2026-11-28 节点 195.121.27.11 实测：拷入后 TP2 AllGather 恢复正常。"""
        if not os.path.exists("/etc/hccl_rootinfo.json"):
            logger.warning(
                "/etc/hccl_rootinfo.json not found in container. On Atlas A5 (950) nodes, "
                "TP>=2 vLLM may hang at HCCL AllGather (EI0006 socket timeout) until "
                "startup_timeout. Fix: mount or copy the host's /etc/hccl_rootinfo.json "
                "into the container."
            )

    def start(self):
        """启动 VLLM 进程并等待其就绪。带重试：vLLM-Ascend 启动时 free memory 检查
        可能因 NPU HBM 回收延迟而瞬时不足，重试 2 次（间隔 30s）可规避。"""
        # 清理编译缓存：量化配置变化后旧缓存会导致 KeyError
        self._clear_vllm_compile_cache()
        # A5 节点 TP>=2 的前提条件检查（只告警）
        self._warn_missing_hccl_rootinfo()

        max_retries = 2
        for attempt in range(max_retries + 1):
            logger.info(f"Starting VLLM server for model: {self.model_path}"
                        + (f" (attempt {attempt + 1}/{max_retries + 1})" if attempt > 0 else ""))
            self.process.start()

            logger.info(f"Waiting for server to be ready at {self.health_check_url} ...")
            if not self._wait_for_ready():
                logger.error(f"VLLM server failed to start. Check log: {self.log_file}")
                # 尝试停止僵尸进程
                try:
                    self.stop()
                except:
                    pass
                if attempt < max_retries:
                    logger.info(f"Retrying in 30s to allow NPU HBM release (attempt {attempt + 2}/{max_retries + 1})...")
                    time.sleep(30)
                    continue
                return False

            logger.info("VLLM server started successfully.")
            return True

        return False

    def stop(self):
        """停止 VLLM 进程。"""
        logger.info("Stopping VLLM server...")
        self.process.stop()
        logger.info("VLLM server stopped.")

    def _wait_for_ready(self):
        """轮询健康检查接口，同时检测 vLLM 子进程是否已崩溃退出。"""
        start_time = time.time()
        while time.time() - start_time < self.startup_timeout:
            # 优先检测子进程是否已退出（崩溃即退出，无需傻等满超时）
            if self.process and self.process.process:
                rc = self.process.process.poll()
                if rc is not None:
                    logger.error(
                        f"VLLM process (PID {self.process.process.pid}) exited "
                        f"with code {rc} before server became ready. "
                        f"Check log: {self.log_file}"
                    )
                    return False

            try:
                resp = requests.get(self.health_check_url, timeout=3)
                if resp.status_code == 200:
                    return True
            except requests.ConnectionError:
                # 服务器尚未监听端口
                pass
            except Exception as e:
                # 其他错误 (e.g., 500 internal server error during init)
                logger.debug(f"Health check received non-connection error: {e}")

            time.sleep(5)  # 5秒轮询间隔

        logger.error(f"Server startup timed out after {self.startup_timeout} seconds.")
        return False
