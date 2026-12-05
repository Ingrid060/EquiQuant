# -*- coding: utf-8 -*-
"""src/modules/env_checker.py 的单元测试。"""
import sys

from src.modules import env_checker
from src.modules.env_checker import check_requirements, check_shell_command, get_pkg_version


class TestGetPkgVersion:
    def test_installed_package(self):
        version = get_pkg_version("pytest")

        assert version.startswith("Installed (Version: ") and version.endswith(")")

    def test_missing_package(self):
        assert get_pkg_version("eq-package-that-does-not-exist") == "Not Installed"

    def test_unexpected_error_is_reported_not_raised(self, monkeypatch):
        def boom(name):
            raise RuntimeError("metadata broken")

        monkeypatch.setattr(env_checker.metadata, "version", boom)

        assert get_pkg_version("pytest") == "Error checking: metadata broken"


class TestCheckShellCommand:
    def test_found_command(self, monkeypatch):
        monkeypatch.setattr(env_checker.shutil, "which", lambda name: "/usr/bin/" + name)

        status = check_shell_command("msmodelslim")

        assert status == "Found (Path: /usr/bin/msmodelslim)"

    def test_missing_command(self, monkeypatch):
        monkeypatch.setattr(env_checker.shutil, "which", lambda name: None)

        assert check_shell_command("msmodelslim") == "Command not found"


class TestCheckRequirements:
    def _patch_checks(self, monkeypatch, shell_found=True, missing_pips=()):
        seen = {"shell": [], "pip": []}

        def fake_shell(name):
            seen["shell"].append(name)
            return "Found (Path: /usr/bin/x)" if shell_found else "Command not found"

        def fake_pip(name):
            seen["pip"].append(name)
            return "Not Installed" if name in missing_pips else "Installed (Version: 1.0)"

        monkeypatch.setattr(env_checker, "check_shell_command", fake_shell)
        monkeypatch.setattr(env_checker, "get_pkg_version", fake_pip)
        return seen

    def test_all_present_passes(self, monkeypatch, capsys):
        seen = self._patch_checks(monkeypatch)

        assert check_requirements() is True
        assert seen["shell"] == ["msmodelslim"]
        assert seen["pip"] == ["vllm", "vllm-ascend", "torch", "torch-npu", "ais-bench-benchmark", "llmcompressor"]
        out = capsys.readouterr().out
        assert "--- Environment Dependency Check Report---" in out
        assert f"python".ljust(len("ais-bench-benchmark") + 2) in out
        assert sys.version.split()[0] in out
        assert "msmodelslim" in out and "Not Installed" not in out
        assert "--- Check complete ---" in out

    def test_missing_shell_tool_fails_the_check(self, monkeypatch, capsys):
        self._patch_checks(monkeypatch, shell_found=False)

        assert check_requirements() is False
        assert "Command not found" in capsys.readouterr().out

    def test_missing_optional_pip_packages_do_not_fail_the_check(self, monkeypatch, capsys):
        self._patch_checks(monkeypatch, missing_pips=("llmcompressor", "torch-npu"))

        # 只有 msmodelslim 命令行工具缺失才判定失败；pip 包缺失只在报告中列出
        assert check_requirements() is True
        assert capsys.readouterr().out.count("Not Installed") == 2


def test_import_via_src_modules_package():
    # main.py 使用 from src.modules import check_requirements
    from src.modules import check_requirements as exported

    assert exported is check_requirements
