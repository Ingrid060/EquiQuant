# -*- coding: utf-8 -*-
"""src/utils/file_io.py 与 src/utils/model_inspector.py 的单元测试。"""
import json

import pytest
import yaml

from src.utils import file_io
from src.utils.model_inspector import ModelInspector


class TestReadYaml:
    def test_reads_mapping(self, tmp_path):
        path = tmp_path / "a.yaml"
        path.write_text(yaml.safe_dump({"a": 1, "b": ["x", "y"]}), encoding="utf-8")

        assert file_io.read_yaml(str(path)) == {"a": 1, "b": ["x", "y"]}

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            file_io.read_yaml(str(tmp_path / "missing.yaml"))

    def test_invalid_yaml_raises(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text("a: [unclosed", encoding="utf-8")

        with pytest.raises(yaml.YAMLError):
            file_io.read_yaml(str(path))

    def test_non_mapping_documents_are_returned_as_is(self, tmp_path):
        path = tmp_path / "list.yaml"
        path.write_text("- a\n- b\n", encoding="utf-8")

        assert file_io.read_yaml(str(path)) == ["a", "b"]

    def test_does_not_execute_python_tags(self, tmp_path):
        path = tmp_path / "evil.yaml"
        path.write_text("!!python/object/apply:os.system ['echo pwned']", encoding="utf-8")

        with pytest.raises(yaml.YAMLError):
            file_io.read_yaml(str(path))


class TestWriteYaml:
    def test_writes_and_creates_parent_directories(self, tmp_path):
        path = tmp_path / "nested" / "dirs" / "out.yaml"

        assert file_io.write_yaml({"a": 1}, str(path)) is True
        assert yaml.safe_load(path.read_text(encoding="utf-8")) == {"a": 1}

    def test_keeps_key_insertion_order(self, tmp_path):
        path = tmp_path / "out.yaml"
        data = {"z_last": 1, "a_first": 2, "m_middle": 3}

        file_io.write_yaml(data, str(path))

        keys = list(yaml.safe_load(path.read_text(encoding="utf-8")).keys())
        assert keys == ["z_last", "a_first", "m_middle"]

    def test_keeps_non_ascii_characters(self, tmp_path):
        path = tmp_path / "out.yaml"

        file_io.write_yaml({"name": "中文标签"}, str(path))

        assert yaml.safe_load(path.read_text(encoding="utf-8"))["name"] == "中文标签"

    def test_returns_false_when_target_cannot_be_written(self, tmp_path):
        assert file_io.write_yaml({"a": 1}, str(tmp_path)) is False


class TestEnsureDirExists:
    def test_creates_nested_directories(self, tmp_path):
        target = tmp_path / "x" / "y"

        file_io.ensure_dir_exists(str(target))

        assert target.is_dir()

    def test_existing_directory_is_left_untouched(self, tmp_path):
        marker = tmp_path / "keep.txt"
        marker.write_text("x", encoding="utf-8")

        file_io.ensure_dir_exists(str(tmp_path))

        assert marker.exists()

    def test_empty_path_is_ignored(self):
        file_io.ensure_dir_exists("")
        file_io.ensure_dir_exists(None)


class TestCleanDirectory:
    def test_removes_content_and_recreates_directory(self, tmp_path):
        target = tmp_path / "work"
        (target / "sub").mkdir(parents=True)
        (target / "sub" / "file.bin").write_bytes(b"0" * 10)

        assert file_io.clean_directory(str(target)) is True
        assert target.is_dir()
        assert list(target.iterdir()) == []

    def test_creates_directory_when_missing(self, tmp_path):
        target = tmp_path / "new_dir"

        assert file_io.clean_directory(str(target)) is True
        assert target.is_dir()


class TestModelInspector:
    def _write_model_config(self, tmp_path, config):
        model_dir = tmp_path / "model"
        model_dir.mkdir(exist_ok=True)
        (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return str(model_dir)

    def test_reads_num_hidden_layers(self, tmp_path):
        model_path = self._write_model_config(tmp_path, {"num_hidden_layers": 4})

        assert ModelInspector.get_num_hidden_layers(model_path) == 4

    def test_missing_config_json_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ModelInspector.get_num_hidden_layers(str(tmp_path / "no_such_model"))

    def test_missing_num_hidden_layers_raises(self, tmp_path):
        model_path = self._write_model_config(tmp_path, {"model_type": "qwen3"})

        with pytest.raises(KeyError):
            ModelInspector.get_num_hidden_layers(model_path)

    def test_generates_layer_names_from_pattern(self, tmp_path):
        model_path = self._write_model_config(tmp_path, {"num_hidden_layers": 3})

        layers = ModelInspector.get_layers_by_pattern(model_path, "model.layers.{i}.mlp.down_proj")

        assert layers == [f"model.layers.{i}.mlp.down_proj" for i in range(3)]

    def test_pattern_without_placeholder_is_returned_as_is(self, tmp_path):
        model_path = self._write_model_config(tmp_path, {"num_hidden_layers": 3})

        assert ModelInspector.get_layers_by_pattern(model_path, "lm_head") == ["lm_head"]

    def test_invalid_model_returns_empty_list(self, tmp_path):
        model_path = self._write_model_config(tmp_path, {})

        assert ModelInspector.get_layers_by_pattern(model_path, "model.layers.{i}") == []
