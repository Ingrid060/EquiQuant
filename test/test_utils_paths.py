# -*- coding: utf-8 -*-
"""src/utils/paths.py 的单元测试：工作区路径的解析规则。

规则（三类路径一致）：
  1. 先取环境变量；取不到或取到的值不可用时告警；
  2. 再取 config.yaml 中的值：相对路径按 workspace_base_dir 解析，绝对路径原样使用；
  3. 都没有时用 <workspace_base_dir>/<默认目录名>。
"""
import os

import pytest
import yaml

from src.utils import paths


def _join(base, *parts):
    return os.path.join(str(base), *parts)


class TestNormalizePath:
    def test_relative_path_is_resolved_against_cwd(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        assert paths.normalize_path("a/b") == _join(tmp_path, "a", "b")

    def test_surrounding_whitespace_is_stripped(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        assert paths.normalize_path("  a  ") == _join(tmp_path, "a")

    def test_absolute_path_is_kept(self, tmp_path):
        assert paths.normalize_path(str(tmp_path)) == os.path.abspath(str(tmp_path))

    def test_environment_variables_are_expanded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("EQ_PATH_TEST_VAR", str(tmp_path))

        assert paths.normalize_path("$EQ_PATH_TEST_VAR/x") == _join(tmp_path, "x")

    def test_user_home_is_expanded(self):
        assert not paths.normalize_path("~/eq_test").startswith("~")


class TestIsUnder:
    def test_child_directory_is_under_base(self, tmp_path):
        base = _join(tmp_path, "base")

        assert paths.is_under(_join(base, "a", "b"), base)

    def test_base_directory_itself_is_under_base(self, tmp_path):
        base = _join(tmp_path, "base")

        assert paths.is_under(base, base)

    def test_sibling_with_same_prefix_is_not_under_base(self, tmp_path):
        base = _join(tmp_path, "base")

        assert not paths.is_under(_join(tmp_path, "base_extra"), base)

    def test_parent_directory_is_not_under_base(self, tmp_path):
        base = _join(tmp_path, "base")

        assert not paths.is_under(str(tmp_path), base)

    @pytest.mark.skipif(os.name != "nt", reason="仅 Windows 下不同盘符会触发 commonpath 的 ValueError")
    def test_different_drive_letters_return_false(self):
        assert not paths.is_under("D:\\elsewhere", "C:\\base")


class TestInvalidReason:
    def test_none_and_usable_values_have_no_reason(self, tmp_path):
        assert paths._invalid_reason(None, "dir") is None
        assert paths._invalid_reason(str(tmp_path), "dir") is None
        assert paths._invalid_reason(str(tmp_path / "new.log"), "file") is None

    def test_blank_value(self):
        assert paths._invalid_reason("", "dir") == "值为空"
        assert paths._invalid_reason("   ", "file") == "值为空"

    def test_value_with_nul_character(self):
        assert paths._invalid_reason("a\x00b", "dir") == "值含非法字符"

    def test_dir_value_that_is_an_existing_file(self, tmp_path):
        file_path = tmp_path / "a.txt"
        file_path.write_text("x", encoding="utf-8")

        assert paths._invalid_reason(str(file_path), "dir") == "已存在但不是目录"

    def test_file_value_that_is_a_directory(self, tmp_path):
        assert paths._invalid_reason(str(tmp_path), "file") == "是一个目录"

    def test_file_value_whose_parent_is_a_file(self, tmp_path):
        file_path = tmp_path / "a.txt"
        file_path.write_text("x", encoding="utf-8")

        assert paths._invalid_reason(str(file_path / "log.txt"), "file") == "上级路径不是目录"


class TestEnvPath:
    def test_unset_variable_returns_none(self, monkeypatch):
        monkeypatch.delenv("EQ_PATH_TEST_VAR", raising=False)

        assert paths.env_path("EQ_PATH_TEST_VAR") is None

    def test_valid_variable_is_normalized(self, tmp_path, monkeypatch):
        monkeypatch.setenv("EQ_PATH_TEST_VAR", " " + str(tmp_path) + " ")

        assert paths.env_path("EQ_PATH_TEST_VAR") == os.path.abspath(str(tmp_path))

    def test_invalid_variable_returns_none_and_warns(self, monkeypatch, eq_log):
        monkeypatch.setenv("EQ_PATH_TEST_VAR", "")

        assert paths.env_path("EQ_PATH_TEST_VAR") is None
        assert any("EQ_PATH_TEST_VAR" in r.getMessage() and "不可用" in r.getMessage()
                   for r in eq_log.records)


class TestJoinBaseDir:
    def test_relative_value_is_joined_to_base_dir(self, tmp_path):
        base = str(tmp_path)

        assert paths.join_base_dir(base, "logs/x") == _join(base, "logs", "x")

    def test_absolute_value_is_kept(self, tmp_path):
        other = str(tmp_path / "elsewhere")

        assert paths.join_base_dir(str(tmp_path / "base"), other) == os.path.abspath(other)


class TestResolveWorkspaceBaseDir:
    def test_environment_variable_wins_over_config(self, tmp_path, monkeypatch):
        env_dir = str(tmp_path / "from_env")
        monkeypatch.setenv(paths.ENV_WORKSPACE_BASE_DIR, env_dir)

        result = paths.resolve_workspace_base_dir("from_config")

        assert result == os.path.abspath(env_dir)
        assert os.environ[paths.ENV_WORKSPACE_BASE_DIR] == result

    def test_relative_config_value_is_resolved_against_cwd(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        result = paths.resolve_workspace_base_dir("ws")

        assert result == _join(tmp_path, "ws")
        assert os.path.isdir(result)
        assert os.environ[paths.ENV_WORKSPACE_BASE_DIR] == result

    def test_blank_config_value_falls_back_to_default_workspace(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        result = paths.resolve_workspace_base_dir("   ")

        assert result == _join(tmp_path, paths.ORIGINAL_BASE_DIR_NAME)
        assert os.environ[paths.ENV_WORKSPACE_BASE_DIR] == result

    def test_invalid_environment_variable_falls_back_to_config(self, tmp_path, monkeypatch, eq_log):
        monkeypatch.setenv(paths.ENV_WORKSPACE_BASE_DIR, "   ")

        result = paths.resolve_workspace_base_dir(str(tmp_path / "ws"))

        assert result == _join(tmp_path, "ws")
        assert any(paths.ENV_WORKSPACE_BASE_DIR in r.getMessage() for r in eq_log.records)


class TestResolveWorkspaceDir:
    # 用 conftest 会统一清理的 EQ_* 键，避免 resolve_workspace_dir 写回的环境变量在用例间残留
    ENV_KEY = paths.ENV_AISBENCH_LOG_DIR

    def _resolve(self, cfg_value, base_dir):
        return paths.resolve_workspace_dir(
            cfg_value, self.ENV_KEY, "default_name", base_dir, "aisbench_log_dir"
        )

    def test_default_is_created_under_base_dir(self, tmp_path):
        base = str(tmp_path)

        result = self._resolve(cfg_value=None, base_dir=base)

        assert result == _join(base, "default_name")
        assert os.environ[self.ENV_KEY] == result
        # 只解析路径，不创建目录
        assert not os.path.exists(result)

    def test_relative_config_value_is_resolved_under_base_dir(self, tmp_path):
        base = str(tmp_path)

        result = self._resolve(cfg_value="my_logs", base_dir=base)

        assert result == _join(base, "my_logs")
        assert os.environ[self.ENV_KEY] == result

    def test_absolute_config_value_is_kept_and_warns(self, tmp_path, eq_log):
        outside = str(tmp_path / "outside")

        result = self._resolve(cfg_value=outside, base_dir=str(tmp_path / "base"))

        assert result == os.path.abspath(outside)
        assert any("不在 workspace_base_dir 下" in r.getMessage() for r in eq_log.records)

    def test_environment_variable_wins_over_config(self, tmp_path, monkeypatch):
        env_dir = str(tmp_path / "from_env")
        monkeypatch.setenv(self.ENV_KEY, env_dir)

        result = self._resolve(cfg_value="my_logs", base_dir=str(tmp_path / "base"))

        assert result == os.path.abspath(env_dir)
        assert os.environ[self.ENV_KEY] == result

    def test_invalid_environment_variable_falls_back_to_config(self, tmp_path, monkeypatch, eq_log):
        a_file = tmp_path / "a.txt"
        a_file.write_text("x", encoding="utf-8")
        monkeypatch.setenv(self.ENV_KEY, str(a_file))
        base = str(tmp_path / "base")

        result = self._resolve(cfg_value="my_logs", base_dir=base)

        assert result == _join(base, "my_logs")
        assert os.environ[self.ENV_KEY] == result
        assert any(self.ENV_KEY in r.getMessage() and "不可用" in r.getMessage()
                   for r in eq_log.records)


class TestDefaultMainLogFile:
    def test_main_log_environment_variable_wins(self, tmp_path, monkeypatch):
        log_file = str(tmp_path / "custom.log")
        monkeypatch.setenv(paths.ENV_MAIN_LOG_FILE, log_file)

        assert paths.default_main_log_file() == os.path.abspath(log_file)

    def test_falls_back_to_workspace_logs_dir(self, tmp_path, monkeypatch):
        base = str(tmp_path / "ws")
        monkeypatch.setenv(paths.ENV_WORKSPACE_BASE_DIR, base)

        assert paths.default_main_log_file() == _join(
            base, paths.DEFAULT_LOGS_DIR_NAME, paths.DEFAULT_MAIN_LOG_NAME
        )

    def test_falls_back_to_original_relative_path(self):
        assert paths.default_main_log_file() == paths.ORIGINAL_MAIN_LOG_FILE

    def test_invalid_main_log_variable_falls_back_to_workspace(self, tmp_path, monkeypatch, eq_log):
        base = str(tmp_path / "ws")
        monkeypatch.setenv(paths.ENV_WORKSPACE_BASE_DIR, base)
        # 已存在的目录不能当日志文件用
        monkeypatch.setenv(paths.ENV_MAIN_LOG_FILE, str(tmp_path))

        assert paths.default_main_log_file() == _join(
            base, paths.DEFAULT_LOGS_DIR_NAME, paths.DEFAULT_MAIN_LOG_NAME
        )
        assert any(paths.ENV_MAIN_LOG_FILE in r.getMessage() and "不可用" in r.getMessage()
                   for r in eq_log.records)


class TestBootstrapWorkspaceEnv:
    def _write_config(self, tmp_path, body):
        config_dir = tmp_path / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "config.yaml").write_text(body, encoding="utf-8")

    def test_config_value_is_resolved_and_exported(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        self._write_config(tmp_path, "workspace_base_dir: ws\n")

        result = paths.bootstrap_workspace_env("config/config.yaml")

        assert result == _join(tmp_path, "ws")
        assert os.path.isdir(result)
        assert os.environ[paths.ENV_WORKSPACE_BASE_DIR] == result
        assert "来源：config.yaml" in capsys.readouterr().out

    def test_environment_variable_wins(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        self._write_config(tmp_path, "workspace_base_dir: ws\n")
        env_dir = str(tmp_path / "from_env")
        monkeypatch.setenv(paths.ENV_WORKSPACE_BASE_DIR, env_dir)

        result = paths.bootstrap_workspace_env("config/config.yaml")

        assert result == os.path.abspath(env_dir)
        assert os.environ[paths.ENV_WORKSPACE_BASE_DIR] == result
        assert "来源：环境变量" in capsys.readouterr().out

    def test_missing_config_file_uses_default(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)

        result = paths.bootstrap_workspace_env("config/config.yaml")

        assert result == _join(tmp_path, paths.ORIGINAL_BASE_DIR_NAME)
        assert os.environ[paths.ENV_WORKSPACE_BASE_DIR] == result
        assert "[workspace][WARN]" in capsys.readouterr().out

    def test_unreadable_config_uses_default(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        self._write_config(tmp_path, "workspace_base_dir: [unclosed\n")

        result = paths.bootstrap_workspace_env("config/config.yaml")

        assert result == _join(tmp_path, paths.ORIGINAL_BASE_DIR_NAME)
        assert "[workspace][WARN]" in capsys.readouterr().out

    def test_blank_config_value_uses_default(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        self._write_config(tmp_path, yaml.safe_dump({"workspace_base_dir": ""}))

        result = paths.bootstrap_workspace_env("config/config.yaml")

        assert result == _join(tmp_path, paths.ORIGINAL_BASE_DIR_NAME)
        assert "来源：默认值" in capsys.readouterr().out

    def test_uncreatable_base_dir_returns_none_and_clears_env(self, tmp_path, monkeypatch, capsys):
        blocker = tmp_path / "a.txt"
        blocker.write_text("x", encoding="utf-8")
        monkeypatch.setenv(paths.ENV_WORKSPACE_BASE_DIR, str(blocker / "ws"))

        result = paths.bootstrap_workspace_env("config/config.yaml")

        assert result is None
        assert paths.ENV_WORKSPACE_BASE_DIR not in os.environ
        assert "无法创建 workspace_base_dir" in capsys.readouterr().out


class TestChildProcessCwd:
    def test_returns_workspace_base_dir_from_environment(self, tmp_path, monkeypatch):
        base = str(tmp_path / "ws")
        monkeypatch.setenv(paths.ENV_WORKSPACE_BASE_DIR, base)

        assert paths.child_process_cwd() == os.path.abspath(base)

    def test_returns_none_when_workspace_is_unknown(self, eq_log):
        assert paths.child_process_cwd() is None
        assert any("未解析到 workspace_base_dir" in r.getMessage() for r in eq_log.records)
