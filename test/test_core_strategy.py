# -*- coding: utf-8 -*-
"""src/core/strategy.py 的单元测试：精度判定与容差区间。"""
import pytest

from src.core.strategy import TuningStrategy


TARGETS = {"ceval": {"target_accuracy": 70.0, "tolerance_ratio": 0.01}, "boolq": {"target_accuracy": 80.0}}


class TestInit:
    def test_initial_fallback_is_copied(self):
        fallback = ["lm_head"]
        strategy = TuningStrategy(fallback)

        assert strategy.current_fallback == ["lm_head"]
        assert strategy.current_fallback is not fallback
        assert strategy.history == []
        assert strategy.best_result is None

    def test_strategy_initialized_log(self, eq_log):
        TuningStrategy(["lm_head", "a"])

        assert any("Strategy initialized" in r.getMessage() and "2" in r.getMessage() for r in eq_log.records)


class TestNextTrial:
    def test_first_trial_returns_initial_fallback(self, eq_log):
        strategy = TuningStrategy(["lm_head"])

        assert strategy.next_trial(None, TARGETS) == ["lm_head"]
        assert strategy.history == []
        assert any("First trial" in r.getMessage() for r in eq_log.records)

    def test_all_datasets_passing_stops_with_success(self):
        strategy = TuningStrategy(["lm_head"])
        results = {"ceval": 70.0, "boolq": 80.0}

        assert strategy.next_trial(results, TARGETS) == "STOP_SUCCESS"
        assert strategy.best_result == {"fallback": ["lm_head"], "results": results}
        assert strategy.history == [{"fallback": ["lm_head"], "results": results}]

    def test_any_dataset_failing_stops_with_failure(self, eq_log):
        strategy = TuningStrategy(["lm_head"])

        # ceval 低于下界 69.3，boolq 达标
        assert strategy.next_trial({"ceval": 60.0, "boolq": 80.0}, TARGETS) == "STOP_FAILED"
        assert strategy.best_result is None
        assert any("ceval" in r.getMessage() and "STOP_FAILED" in r.getMessage() for r in eq_log.records)

    def test_history_records_every_evaluated_trial(self):
        strategy = TuningStrategy([])
        strategy.next_trial({"ceval": 60.0}, TARGETS)
        strategy.next_trial({"ceval": 70.0}, TARGETS)

        assert [h["results"] for h in strategy.history] == [{"ceval": 60.0}, {"ceval": 70.0}]


class TestEvaluateResults:
    def test_none_results_fail_every_dataset(self):
        strategy = TuningStrategy([])

        assert strategy.evaluate_results(None, TARGETS) == (False, ["ceval", "boolq"])

    def test_missing_dataset_is_reported_as_failed(self, eq_log):
        strategy = TuningStrategy([])

        assert strategy.evaluate_results({"ceval": 70.0}, TARGETS) == (False, ["boolq"])
        assert any("Missing accuracy result for dataset 'boolq'" in r.getMessage() for r in eq_log.records)

    def test_bounds_are_inclusive(self):
        strategy = TuningStrategy([])

        all_passed, failed = strategy.evaluate_results({"ceval": 69.3, "boolq": 80.0}, TARGETS)
        assert (all_passed, failed) == (True, [])
        assert strategy.evaluate_results({"ceval": 70.7, "boolq": 80.0}, TARGETS) == (True, [])

    @pytest.mark.parametrize("value", [69.29, 70.71])
    def test_value_outside_bounds_fails_with_warning(self, value, eq_log):
        strategy = TuningStrategy([])

        all_passed, failed = strategy.evaluate_results({"ceval": value, "boolq": 80.0}, TARGETS)

        assert (all_passed, failed) == (False, ["ceval"])
        assert any("[Dataset: ceval]" in r.getMessage() and r.levelname == "WARNING" for r in eq_log.records)

    def test_datasets_without_targets_are_ignored(self):
        strategy = TuningStrategy([])

        assert strategy.evaluate_results({"ceval": 70.0, "boolq": 80.0, "extra": 1.0}, TARGETS) == (True, [])

    def test_no_targets_passes_trivially(self):
        assert TuningStrategy([]).evaluate_results({}, {}) == (True, [])


class TestCalculateBounds:
    def test_relative_tolerance(self):
        assert TuningStrategy([])._calculate_bounds({"target_accuracy": 70.0, "tolerance_ratio": 0.01}) == (
            pytest.approx(69.3),
            pytest.approx(70.7),
        )

    def test_plain_number_has_no_tolerance(self):
        assert TuningStrategy([])._calculate_bounds(50.0) == (50.0, 50.0)

    def test_default_tolerance_is_one_percent(self):
        lower, upper = TuningStrategy([])._calculate_bounds({"target": 100.0})
        assert (lower, upper) == pytest.approx((99.0, 101.0))

    @pytest.mark.parametrize("target_cfg", [
        {"target_accuracy": 80.0},
        {"target": 80.0},
        {"target_accuracy": 80.0, "tolerance": 0.05},
        {"target": 80.0, "tolerance": 0.05},
        {"target": 80.0, "tolerance_ratio": 0.05},
    ])
    def test_target_and_tolerance_aliases(self, target_cfg):
        tolerance = target_cfg.get("tolerance_ratio", target_cfg.get("tolerance", 0.01))

        assert TuningStrategy([])._calculate_bounds(target_cfg) == pytest.approx(
            (80.0 * (1 - tolerance), 80.0 * (1 + tolerance))
        )

    def test_missing_target_raises(self):
        with pytest.raises(ValueError, match="Target accuracy"):
            TuningStrategy([])._calculate_bounds({"tolerance_ratio": 0.01})
