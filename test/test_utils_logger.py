# -*- coding: utf-8 -*-
"""src/utils/logger.py 的单元测试。"""
import logging
import os

from src.utils import logger as logger_module
from src.utils import paths


def _flush_project_logger():
    for handler in logger_module.logger.handlers:
        handler.flush()


def test_default_log_file_comes_from_environment_at_import_time():
    # conftest 在导入 src 之前把 EQ_MAIN_LOG_FILE 指到了临时目录
    assert os.path.isabs(logger_module.DEFAULT_LOG_FILE)


def test_project_logger_writes_to_default_log_file():
    logger_module.logger.info("hello from logger test")
    _flush_project_logger()

    with open(logger_module.DEFAULT_LOG_FILE, "r", encoding="utf-8") as f:
        assert "hello from logger test" in f.read()


def test_project_logger_does_not_propagate_to_root():
    assert logger_module.logger.propagate is False
    assert logging.getLogger("EquiQuant") is logger_module.logger


def test_setup_logger_without_file_only_logs_to_stdout(capsys):
    log = logger_module.setup_logger(name="EqTestNoFile")

    assert all(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in log.handlers)
    log.info("to stdout only")
    assert "to stdout only" in capsys.readouterr().out


def test_setup_logger_creates_directory_and_appends(tmp_path):
    log_file = tmp_path / "logs" / "nested" / "run.log"

    log = logger_module.setup_logger(name="EqTestFile", log_file=str(log_file))
    log.info("first")
    log.info("second")
    _flush_project_logger()

    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "first" in content and "second" in content


def test_setup_logger_replaces_previous_handlers(tmp_path):
    name = "EqTestReplace"
    log_file = str(tmp_path / "run.log")

    logger_module.setup_logger(name=name, log_file=log_file)
    log = logger_module.setup_logger(name=name, log_file=log_file)

    # 重复配置不会累积 handler（否则同一条日志会写多遍）
    assert len(log.handlers) == 2  # 控制台 + 文件
    log.warning("once")
    _flush_project_logger()
    with open(log_file, "r", encoding="utf-8") as f:
        assert f.read().count("once") == 1


def test_setup_logger_respects_handler_levels(tmp_path):
    log_file = tmp_path / "run.log"
    log = logger_module.setup_logger(
        name="EqTestLevels",
        log_file=str(log_file),
        console_level=logging.WARNING,
        file_level=logging.DEBUG,
    )

    handlers_by_type = {type(h): h for h in log.handlers}
    assert handlers_by_type[logging.StreamHandler].level == logging.WARNING
    assert handlers_by_type[logging.FileHandler].level == logging.DEBUG
    assert log.level == logging.DEBUG


def test_setup_logger_continues_when_log_file_cannot_be_created(tmp_path, capsys):
    # 日志路径的上级是一个普通文件，无法创建目录
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")

    log = logger_module.setup_logger(name="EqTestBadPath", log_file=str(blocker / "run.log"))

    assert any(isinstance(h, logging.FileHandler) for h in log.handlers) is False
    assert "Failed to create log file handler" in capsys.readouterr().out
    log.info("still works")


def test_default_log_file_fallback_matches_paths_module():
    # logger 与 paths 共用同一组环境变量名
    assert logger_module.DEFAULT_LOG_FILE != paths.ORIGINAL_MAIN_LOG_FILE or not os.environ.get(
        paths.ENV_MAIN_LOG_FILE
    )
