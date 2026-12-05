# -*- coding: utf-8 -*-
"""src/aqt/sensitivity.py 的单元测试：敏感度指标、层名分组。

指标的数学部分依赖 torch，这里用一个极简的假张量替换 torch / torch.nn.functional
里被用到的几个函数（只验证接线：调用顺序、归约方式、dim、eps 等），
数值由纯 Python 计算给出。
"""
import math

import pytest

from src.aqt import sensitivity
from src.aqt.sensitivity import (
    SUPPORTED_SENSITIVITY_METRICS,
    calculate_losses,
    cosine_sim,
    get_layer_sensitivity_group_mapping,
    get_sensitivity_metric,
    get_subset_layer_names,
    kl_div,
    mse,
    relative_l2,
    snr,
)


class FakeTensor:
    """按行存储的假张量：data 是扁平的浮点列表，shape 是 (行数, 列数) 或 (元素数,)。"""

    def __init__(self, data, shape=None, tag=None):
        self.data = [float(x) for x in data]
        self.shape = tuple(shape) if shape is not None else (len(self.data),)
        self.tag = tag
        self.calls = []

    @property
    def rows(self):
        if len(self.shape) == 1:
            return [self.data]
        width = self.shape[-1]
        return [self.data[i:i + width] for i in range(0, len(self.data), width)]

    def float(self):
        self.calls.append("float")
        return self

    def npu(self):
        self.calls.append("npu")
        return self

    def dim(self):
        return len(self.shape)

    def view(self, *shape):
        self.calls.append(("view", shape))
        return FakeTensor(self.data, shape)

    def __sub__(self, other):
        return FakeTensor([a - b for a, b in zip(self.data, other.data)], self.shape)

    def __add__(self, scalar):
        return FakeTensor([a + scalar for a in self.data], self.shape)

    def __truediv__(self, other):
        divisor = other.data[0] if isinstance(other, FakeTensor) else other
        return FakeTensor([a / divisor for a in self.data], self.shape)

    def __mul__(self, scalar):
        return FakeTensor([a * scalar for a in self.data], self.shape)

    __rmul__ = __mul__

    def mean(self):
        return FakeTensor([sum(self.data) / len(self.data)], ())

    def item(self):
        assert len(self.data) == 1
        return self.data[0]


def _norm(tensor, p="fro"):
    assert p == "fro"
    return FakeTensor([math.sqrt(sum(x * x for x in tensor.data))])


def _pow(tensor, exponent):
    assert exponent == 2
    return FakeTensor([x ** exponent for x in tensor.data], tensor.shape)


def _log10(tensor):
    return FakeTensor([math.log10(x) for x in tensor.data], tensor.shape)


def _mse_loss(y_fake, y_true, reduction):
    assert reduction == "mean"
    return FakeTensor([sum((f - t) ** 2 for f, t in zip(y_fake.data, y_true.data)) / len(y_true.data)])


def _cosine_similarity(a, b, dim):
    assert dim == -1
    sims = []
    for row_a, row_b in zip(a.rows, b.rows):
        dot = sum(x * y for x, y in zip(row_a, row_b))
        norm_a = math.sqrt(sum(x * x for x in row_a))
        norm_b = math.sqrt(sum(y * y for y in row_b))
        sims.append(dot / (norm_a * norm_b))
    return FakeTensor(sims, (len(sims),))


def _log_softmax(tensor, dim):
    assert dim == -1
    return FakeTensor(tensor.data, tensor.shape, tag="log_softmax")


def _softmax(tensor, dim):
    assert dim == -1
    return FakeTensor(tensor.data, tensor.shape, tag="softmax")


def _kl_div(log_probs, probs, reduction):
    assert reduction == "batchmean"
    assert (log_probs.tag, probs.tag) == ("log_softmax", "softmax")
    return FakeTensor([0.42])


@pytest.fixture
def fake_torch(monkeypatch):
    """把指标用到的 torch 函数替换成基于 FakeTensor 的实现（torch 桩里没有这些属性，所以 raising=False）。"""
    for name, value in (
        ("mse_loss", _mse_loss), ("cosine_similarity", _cosine_similarity),
        ("log_softmax", _log_softmax), ("softmax", _softmax), ("kl_div", _kl_div),
    ):
        monkeypatch.setattr(sensitivity.F, name, value, raising=False)
    for name, value in (("norm", _norm), ("pow", _pow), ("log10", _log10)):
        monkeypatch.setattr(sensitivity.torch, name, value, raising=False)


def tensor(*rows, tag=None):
    return FakeTensor([x for row in rows for x in row], (len(rows), len(rows[0])), tag)


class TestMetrics:
    def test_mse(self, fake_torch):
        # mse_loss(y_fake, y_true, reduction="mean")
        assert mse(tensor([1, 2, 4]), tensor([1, 2, 2])) == pytest.approx(4 / 3)

    def test_cosine_sim(self, fake_torch):
        # loss = max(0, 1 - 各行余弦相似度的均值)：截断的是 loss，余弦为负时 loss 可以大于 1
        assert cosine_sim(tensor([1, 0]), tensor([1, 0])) == 0.0
        assert cosine_sim(tensor([1, 0], [0, 1]), tensor([0, 1], [0, 1])) == pytest.approx(0.5)
        assert cosine_sim(tensor([1, 0]), tensor([-1, 0])) == 2.0

    def test_relative_l2(self, fake_torch):
        assert relative_l2(tensor([3, 4]), tensor([0, 0])) == pytest.approx(5 / (5 + 1e-8))
        assert relative_l2(tensor([3, 4]), tensor([3, 4])) == pytest.approx(0 / (5 + 1e-8))

    def test_snr(self, fake_torch):
        assert snr(tensor([3, 4]), tensor([0, 0])) == pytest.approx(10 * math.log10(25 / (25 + 1e-8)))
        assert snr(tensor([3, 4]), tensor([3, 4])) == pytest.approx(10 * math.log10(25 / 1e-8))

    def test_kl_div(self, fake_torch):
        # kl_div(F.log_softmax(y_fake), F.softmax(y_true), reduction="batchmean")
        assert kl_div(tensor([1, 2], tag="fake"), tensor([3, 4], tag="true")) == 0.42

    def test_metric_names(self):
        assert list(SUPPORTED_SENSITIVITY_METRICS) == ["cosine", "mse", "relative_l2", "snr_db", "kl_div"]

    def test_get_sensitivity_metric(self):
        assert get_sensitivity_metric("mse") is mse
        assert get_sensitivity_metric("snr_db") is snr

        with pytest.raises(NotImplementedError, match="relative_l2"):
            get_sensitivity_metric("hessian")


class TestCalculateLosses:
    def test_all_metrics_by_default(self, fake_torch, eq_log):
        results = calculate_losses(tensor([1, 2], [3, 4]), tensor([1, 2], [3, 3]))

        assert list(results) == ["cosine", "mse", "relative_l2", "snr_db", "kl_div"]
        assert results["mse"] == pytest.approx(1 / 4)
        assert results["kl_div"] == 0.42
        assert any("No metrics specified" in r.getMessage() for r in eq_log.records)

    def test_selected_metrics_only(self, fake_torch):
        results = calculate_losses(tensor([1, 2]), tensor([1, 2]), metrics=["mse"])

        assert list(results) == ["mse"]
        assert results["mse"] == 0.0

    def test_inputs_are_moved_to_npu_and_flattened(self, fake_torch):
        y_true = FakeTensor(range(24), (2, 3, 4))
        y_fake = FakeTensor(range(24), (2, 3, 4))

        calculate_losses(y_true, y_fake, metrics=["mse"])

        for source in (y_true, y_fake):
            assert "float" in source.calls and "npu" in source.calls
            assert ("view", (-1, 4)) in source.calls

    def test_2d_inputs_are_not_reshaped(self, fake_torch):
        y_true = tensor([1, 2])

        calculate_losses(y_true, tensor([1, 2]), metrics=["mse"])

        assert not any(isinstance(call, tuple) for call in y_true.calls)

    def test_metric_error_is_reported_as_nan(self, fake_torch, monkeypatch, eq_log):
        def boom(y_true, y_fake):
            raise RuntimeError("npu oom")

        monkeypatch.setitem(sensitivity.SUPPORTED_SENSITIVITY_METRICS, "mse", boom)

        results = calculate_losses(tensor([1, 2]), tensor([1, 2]), metrics=["mse", "relative_l2"])

        assert math.isnan(results["mse"])
        assert results["relative_l2"] == 0.0
        assert any("计算 mse 时出错" in r.getMessage() and "npu oom" in r.getMessage() for r in eq_log.records)

    def test_unsupported_metric_raises(self, fake_torch):
        with pytest.raises(NotImplementedError):
            calculate_losses(tensor([1, 2]), tensor([1, 2]), metrics=["hessian"])

    def test_shape_mismatch_raises(self, fake_torch):
        with pytest.raises(AssertionError, match="same shape"):
            calculate_losses(tensor([1, 2]), tensor([1, 2, 3]))


class TestLayerGrouping:
    def test_dense_groups(self):
        mapping = get_layer_sensitivity_group_mapping()

        assert mapping["self_attn.qkv_proj"] == ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
        assert mapping["self_attn.o_proj"] == ["self_attn.o_proj"]
        assert mapping["mlp.gate_up_proj"] == ["mlp.gate_proj", "mlp.up_proj"]
        assert mapping["mlp.down_proj"] == ["mlp.down_proj"]
        assert mapping["mlp.experts"] == ["mlp.experts"]

    def test_moe_groups_are_expanded_per_expert(self):
        experts = get_layer_sensitivity_group_mapping(num_experts=2)["mlp.experts"]

        assert experts == [
            "mlp.experts.0.gate_proj", "mlp.experts.0.up_proj", "mlp.experts.0.down_proj",
            "mlp.experts.1.gate_proj", "mlp.experts.1.up_proj", "mlp.experts.1.down_proj",
        ]

    def test_linear_attention_groups(self):
        mapping = get_layer_sensitivity_group_mapping()

        assert mapping["linear_attn.in_proj_qkvz"] == ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]
        assert mapping["linear_attn.in_proj_ba"] == ["linear_attn.in_proj_b", "linear_attn.in_proj_a"]

    def test_get_subset_layer_names(self):
        mapping = get_layer_sensitivity_group_mapping()

        assert get_subset_layer_names("model.layers.0.self_attn.qkv_proj", mapping) == [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
        ]
        assert get_subset_layer_names("model.layers.3.mlp.gate_up_proj", mapping) == [
            "model.layers.3.mlp.gate_proj", "model.layers.3.mlp.up_proj",
        ]
        # 子串命中：shared_experts.gate_up_proj 不会被 shared_expert.* 的分组抢先匹配
        assert get_subset_layer_names("model.layers.0.mlp.shared_experts.gate_up_proj", mapping) == [
            "model.layers.0.mlp.shared_experts.gate_proj", "model.layers.0.mlp.shared_experts.up_proj",
        ]

    @pytest.mark.parametrize("name", ["lm_head", "model.embed_tokens", "model.norm", "model.layers.0.self_attn.q_proj"])
    def test_names_outside_the_groups_return_an_empty_list(self, name):
        assert get_subset_layer_names(name, get_layer_sensitivity_group_mapping()) == []
