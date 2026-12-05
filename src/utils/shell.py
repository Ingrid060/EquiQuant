import subprocess
import os
import signal
from .logger import logger


class ShellRunner:
    @staticmethod
    def run_cmd(cmd, timeout=None, log_path=None, cwd=None):
        """
        cwd: 子进程的工作目录。vLLM / ais_bench 这类工具会把 runtime/、outputs/、tmp/ 建在
        工作目录下，传入 workspace_base_dir 可以让这些文件统一落在工作区里。
        传入的目录不存在时忽略 cwd，沿用当前工作目录（原来的行为）。
        """
        if cwd is not None and not os.path.isdir(cwd):
            logger.warning(
                f"cwd={cwd} is not a directory, falling back to the current working directory."
            )
            cwd = None
        logger.info(f"Executing: {cmd}")
        if cwd is not None:
            logger.info(f"Working directory of the command: {cwd}")
        log_file = None
        if log_path:
            try:
                log_file = open(log_path, "w", encoding="utf-8")
            except Exception as e:
                logger.error(f"Failed to open log file {log_path}: {e}")

        stdout_lines = []
        process = None
        try:
            process = subprocess.Popen(
                cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, 
                text=True,
                executable="/bin/bash",
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
                cwd=cwd,
            )

            for line in process.stdout:
                stdout_lines.append(line)
                if log_file:
                    log_file.write(line)
                    log_file.flush()

            process.wait(timeout=timeout)
            return_code = process.returncode

            if return_code != 0:
                logger.error(f"Command failed with code {return_code}")

            return return_code == 0, "".join(stdout_lines), ""

        except subprocess.TimeoutExpired:
            logger.error(f"Command timed out after {timeout} seconds: {cmd}")

            if process:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
            
            return False, "".join(stdout_lines), "Timeout"

        except Exception as e:
            logger.error(f"Command execution error: {str(e)}")
            return False, "".join(stdout_lines), f"Exception: {str(e)}"

        finally:
            if log_file:
                log_file.close()
            if process and process.stdout:
                process.stdout.close()


class AsyncProcess:
    """用于管理 vllm 这种需要长期运行的服务进程"""

    def __init__(self, cmd, log_file, cwd=None):
        self.cmd = cmd
        self.process = None
        self.log_path = log_file
        self.log_file = open(log_file, "w")
        # 子进程工作目录（见 ShellRunner.run_cmd 的 cwd 说明）
        self.cwd = cwd if (cwd is not None and os.path.isdir(cwd)) else None
        if cwd is not None and self.cwd is None:
            logger.warning(
                f"cwd={cwd} is not a directory, falling back to the current working directory."
            )

    def start(self):
        logger.info(f"Starting Async Process: {self.cmd}")
        # 2026-11-27: stop() 会关闭日志文件句柄。同一实例再次 start()（VllmServer.start() 的重试）
        # 时必须重新打开，否则 Popen(stdout=已关闭的文件) 抛
        # ValueError: I/O operation on closed file，重试逻辑等于从未生效过。
        # 追加写入以保留上一次失败的日志；bencher 只读日志末尾 200 行做 warmup 失败检测，不受影响。
        if self.log_file is None or self.log_file.closed:
            self.log_file = open(self.log_path, "a")
        # 使用 preexec_fn=os.setsid 创建新的进程组，方便后续能够杀掉整个进程树
        self.process = subprocess.Popen(
            self.cmd,
            shell=True,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
            executable="/bin/bash",
            cwd=self.cwd,
        )

    def stop(self):
        if self.process:
            logger.info(f"Stopping process PID: {self.process.pid}")
            try:
                # 发送 SIGTERM 给整个进程组，确保子进程也能被杀掉
                os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                self.process.wait(timeout=10)
            except Exception as e:
                logger.warning(f"Normal stop failed, forcing kill: {e}")
                try:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                except:
                    pass  # 进程可能已经不在了
        self.log_file.close()
