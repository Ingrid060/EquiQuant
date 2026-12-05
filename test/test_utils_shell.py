# -*- coding: utf-8 -*-
"""src/utils/shell.py 的单元测试：ShellRunner.run_cmd 与 AsyncProcess。

subprocess.Popen 一律替换成记录参数的假对象（conftest 默认禁止真实子进程）。
os.setsid / os.killpg / os.getpgid 与 signal.SIGKILL 只存在于 Linux，
Windows 下用 monkeypatch(raising=False) 补上占位实现。
"""
import io
import os
import signal
import subprocess

import pytest

from src.utils.shell import AsyncProcess, ShellRunner


class FakeProcess:
    def __init__(self, lines=(), returncode=0, wait_error=None):
        self.stdout = io.StringIO("".join(lines))
        self.returncode = returncode
        self.pid = 4242
        self._wait_error = wait_error
        self.wait_timeouts = []

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if self._wait_error is not None:
            raise self._wait_error
        return self.returncode

    def poll(self):
        return self.returncode


@pytest.fixture
def posix_helpers(monkeypatch):
    """补齐 Windows 上缺失的 POSIX 进程组接口，并记录 killpg 调用。"""
    killed = []
    monkeypatch.setattr(os, "setsid", lambda: None, raising=False)
    monkeypatch.setattr(os, "getpgid", lambda pid: 77000 + pid, raising=False)
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: killed.append((pgid, sig)), raising=False)
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    return killed


def _install_popen(monkeypatch, process=None, error=None):
    calls = []

    def fake_popen(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if error is not None:
            raise error
        return process if process is not None else FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    return calls


class TestRunCmd:
    def test_success_returns_output(self, monkeypatch, posix_helpers):
        calls = _install_popen(monkeypatch, FakeProcess(["line1\n", "line2\n"]))

        success, stdout, stderr = ShellRunner.run_cmd("echo hello", timeout=30)

        assert (success, stdout, stderr) == (True, "line1\nline2\n", "")
        cmd, kwargs = calls[0]
        assert cmd == "echo hello"
        assert kwargs["shell"] is True
        assert kwargs["stderr"] == subprocess.STDOUT
        assert kwargs["encoding"] == "utf-8"
        assert kwargs["executable"] == "/bin/bash"
        assert kwargs["start_new_session"] is True
        assert kwargs["cwd"] is None

    def test_non_zero_exit_code_returns_failure(self, monkeypatch, posix_helpers, eq_log):
        _install_popen(monkeypatch, FakeProcess(["boom\n"], returncode=3))

        success, stdout, stderr = ShellRunner.run_cmd("false")

        assert success is False
        assert stdout == "boom\n"
        assert stderr == ""
        assert any("code 3" in r.getMessage() and r.levelname == "ERROR" for r in eq_log.records)

    def test_output_is_tee_d_to_log_file(self, monkeypatch, posix_helpers, tmp_path):
        log_path = str(tmp_path / "cmd.log")
        _install_popen(monkeypatch, FakeProcess(["a\n", "b\n"]))

        success, stdout, _ = ShellRunner.run_cmd("cmd", log_path=log_path)

        assert success
        with open(log_path, "r", encoding="utf-8") as f:
            assert f.read() == "a\nb\n"

    def test_unwritable_log_file_does_not_break_the_command(self, monkeypatch, posix_helpers, eq_log):
        # 用一个已存在的目录当日志文件，open 会失败
        _install_popen(monkeypatch, FakeProcess(["ok\n"]))

        success, stdout, _ = ShellRunner.run_cmd("cmd", log_path=".")

        assert success
        assert stdout == "ok\n"
        assert any("Failed to open log file" in r.getMessage() for r in eq_log.records)

    def test_timeout_kills_the_process_group_and_reports_timeout(self, monkeypatch, posix_helpers, eq_log):
        process = FakeProcess(["partial\n"], wait_error=subprocess.TimeoutExpired(cmd="sleep", timeout=5))
        _install_popen(monkeypatch, process)

        success, stdout, stderr = ShellRunner.run_cmd("sleep 1000", timeout=5)

        assert (success, stdout, stderr) == (False, "partial\n", "Timeout")
        assert process.wait_timeouts == [5]
        assert posix_helpers == [(77000 + process.pid, signal.SIGTERM)]

    def test_timeout_tolerates_already_exited_process(self, monkeypatch, posix_helpers):
        def raise_lookup(pgid, sig):
            raise ProcessLookupError

        monkeypatch.setattr(os, "killpg", raise_lookup, raising=False)
        _install_popen(monkeypatch, FakeProcess(wait_error=subprocess.TimeoutExpired(cmd="x", timeout=1)))

        assert ShellRunner.run_cmd("x", timeout=1) == (False, "", "Timeout")

    def test_popen_error_is_reported_as_exception(self, monkeypatch, posix_helpers):
        _install_popen(monkeypatch, error=OSError("no bash"))

        success, stdout, stderr = ShellRunner.run_cmd("cmd")

        assert success is False
        assert stdout == ""
        assert stderr == "Exception: no bash"

    def test_process_stdout_and_log_file_are_closed(self, monkeypatch, posix_helpers, tmp_path):
        process = FakeProcess(["x\n"])
        _install_popen(monkeypatch, process)
        log_path = str(tmp_path / "cmd.log")

        ShellRunner.run_cmd("cmd", log_path=log_path)

        assert process.stdout.closed

    def test_existing_cwd_is_forwarded_to_popen(self, monkeypatch, posix_helpers, tmp_path):
        calls = _install_popen(monkeypatch)

        ShellRunner.run_cmd("cmd", cwd=str(tmp_path))

        assert calls[0][1]["cwd"] == str(tmp_path)

    def test_missing_cwd_falls_back_to_current_directory(self, monkeypatch, posix_helpers, eq_log, tmp_path):
        calls = _install_popen(monkeypatch)

        ShellRunner.run_cmd("cmd", cwd=str(tmp_path / "no_such_dir"))

        assert calls[0][1]["cwd"] is None
        assert any("is not a directory" in r.getMessage() for r in eq_log.records)


class TestAsyncProcess:
    def test_start_launches_command_in_its_own_session(self, monkeypatch, posix_helpers, tmp_path):
        log_path = str(tmp_path / "vllm.log")
        calls = _install_popen(monkeypatch)
        proc = AsyncProcess("vllm serve", log_path)

        proc.start()

        cmd, kwargs = calls[0]
        assert cmd == "vllm serve"
        assert kwargs["stdout"] is proc.log_file
        assert kwargs["stderr"] == subprocess.STDOUT
        assert kwargs["preexec_fn"] is os.setsid
        assert kwargs["executable"] == "/bin/bash"
        assert proc.process is not None

    def test_start_can_be_called_again_after_stop(self, monkeypatch, posix_helpers, tmp_path):
        # stop() 会关闭日志句柄；再次 start()（VllmServer 的重试）必须重新打开并以追加模式写入
        log_path = str(tmp_path / "vllm.log")
        _install_popen(monkeypatch)
        proc = AsyncProcess("vllm serve", log_path)
        proc.start()
        proc.log_file.write("first attempt\n")
        proc.stop()

        proc.start()
        proc.log_file.write("second attempt\n")
        proc.stop()

        with open(log_path, "r", encoding="utf-8") as f:
            assert f.read() == "first attempt\nsecond attempt\n"

    def test_stop_sends_sigterm_to_the_process_group(self, monkeypatch, posix_helpers, tmp_path):
        process = FakeProcess()
        _install_popen(monkeypatch, process)
        proc = AsyncProcess("serve", str(tmp_path / "log.txt"))
        proc.start()

        proc.stop()

        assert posix_helpers == [(77000 + process.pid, signal.SIGTERM)]
        assert process.wait_timeouts == [10]
        assert proc.log_file.closed

    def test_stop_escalates_to_sigkill_when_sigterm_fails(self, monkeypatch, posix_helpers, tmp_path):
        process = FakeProcess(wait_error=RuntimeError("refused to die"))
        _install_popen(monkeypatch, process)
        proc = AsyncProcess("serve", str(tmp_path / "log.txt"))
        proc.start()

        proc.stop()

        assert posix_helpers == [
            (77000 + process.pid, signal.SIGTERM),
            (77000 + process.pid, signal.SIGKILL),
        ]
        assert proc.log_file.closed

    def test_stop_without_started_process_only_closes_the_log(self, monkeypatch, posix_helpers, tmp_path):
        proc = AsyncProcess("serve", str(tmp_path / "log.txt"))

        proc.stop()

        assert posix_helpers == []
        assert proc.log_file.closed

    def test_missing_cwd_is_ignored_with_warning(self, monkeypatch, posix_helpers, eq_log, tmp_path):
        proc = AsyncProcess("serve", str(tmp_path / "log.txt"), cwd=str(tmp_path / "no_such_dir"))

        assert proc.cwd is None
        assert any("is not a directory" in r.getMessage() for r in eq_log.records)

    def test_existing_cwd_is_kept(self, monkeypatch, posix_helpers, tmp_path):
        proc = AsyncProcess("serve", str(tmp_path / "log.txt"), cwd=str(tmp_path))

        assert proc.cwd == str(tmp_path)
