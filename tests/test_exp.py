"""Integration tests of the experiment workflows on reduced configurations (synthetic models only)."""

import json
from pathlib import Path

import pytest

from exp import exp1, exp2, exp3, exp4, exp5
from src import config


def _shrink(monkeypatch: pytest.MonkeyPatch, **values: object) -> None:
    for name, value in values.items():
        assert hasattr(config, name), name
        monkeypatch.setattr(config, name, value)


def test_exp5_reproduces_remark(tmp_results: Path) -> None:
    res = exp5.run()
    assert res["path_max_abs_error"] < 1e-12
    assert res["closed_form_alpha1_max_abs_error"] < 1e-12
    assert res["m1_nonmonotone"] and res["alpha1_slice_strictly_increasing"]
    assert len(res["alphas_not_u_shaped"]) > 0
    assert (tmp_results / "exp5_metrics.json").exists()


def test_exp4_coin_counterexample_reduced(tmp_results: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _shrink(monkeypatch, EXP4_MC_N_PATHS=200_000, EXP4_LV_N_PATHS_RUN=20_000, EXP4_LV_N_STEPS_RUN=300,
            EXP4_LV_BATCH=20_000, EXP4_BOOTSTRAP_REPS=20)
    res = exp4.run()
    assert res["shapes_(1,2)_all_U"] and res["shapes_(2,3)_all_inverted_U"] and res["shapes_t3_all_flat"]
    assert res["I_3_A"] == res["I_3_B"] == 6.0
    assert res["smile_max_abs_asymmetry"] < 1e-8
    assert res["lv_right_E_(I_LV-6)^+"] > 0.0


def test_exp1_reduced(tmp_results: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _shrink(monkeypatch, EXP1_N_PATHS_RUN=100_000, EXP1_BAYES_SUBSAMPLE=20_000)
    res = exp1.run()
    assert res["heston_all_alpha_slices_nondecreasing_exact"]
    assert res["covariance_identity_max_abs_diff"] < 1e-9
    assert not res["coin_m_nondecreasing"] and res["coin_slices_nondecreasing_any_alpha"] is False


def test_exp2_reduced(tmp_results: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _shrink(monkeypatch, EXP2_MC_N_PATHS_RUN=100_000, EXP2_SERIES_N_PATHS=50_000, EXP2_KL_GRID_RUN=300, EXP2_KL_TERMS=40)
    res = exp2.run()
    assert res["all_maturities_p_positive"] and res["all_maturities_log_concave"]
    assert res["all_maturities_m_strictly_increasing"]
    assert res["riccati_b_max_abs_err"] < 1e-8
    assert res["control_termwise_argument_fails"]


def test_exp3_reduced(tmp_results: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _shrink(monkeypatch, EXP3_N_PATHS_RUN=30_000, EXP3_N_STEPS_RUN=200, EXP3_LV_BATCH=30_000, EXP3_SCALED_N_PATHS=30_000,
            EXP3_N_T_GRID=40, EXP3_N_I_BINS=300)
    res = exp3.run()
    assert res["regularity_lambda_positive"] and res["scaled_all_d_preserved"]
    assert res["right_second_moment_diff"] < 0
    assert json.loads((tmp_results / "exp3_metrics.json").read_text())["n_paths"] == 30_000
