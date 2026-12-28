"""Tests for the optional SHAP summary writer in ``ai_ran_kpi_forecasting.explainability``.

``shap`` is not a declared dependency, so these tests replace ``shap`` and
``matplotlib.pyplot`` with small recording stubs in ``sys.modules``. That keeps
the tests fast and deterministic while still exercising the module's real
logic: the import guard, the fitted-model check, the standardisation passed to
the explainer, output directory creation, and the warning path when the
explainer fails. Rendering a real SHAP beeswarm plot is not covered here.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_ran_kpi_forecasting.explainability import write_shap_summary
from ai_ran_kpi_forecasting.models import RidgeForecastRegressor


def _training_frame() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {
            "lag_1": rng.normal(50.0, 5.0, 40),
            "lag_2": rng.normal(48.0, 4.0, 40),
            "hour": np.arange(40) % 24,
        }
    )
    y = 0.6 * X["lag_1"] + 0.3 * X["lag_2"] + 0.1 * X["hour"]
    return X, y


class _Recorder:
    """Collects the calls the stubs receive."""

    def __init__(self) -> None:
        self.explainer_args: tuple | None = None
        self.explainer_kwargs: dict | None = None
        self.explained: np.ndarray | None = None
        self.beeswarm_kwargs: dict | None = None
        self.savefig_args: tuple | None = None
        self.savefig_kwargs: dict | None = None
        self.closed = False


def _install_stubs(monkeypatch: pytest.MonkeyPatch, fail_with: Exception | None = None) -> _Recorder:
    rec = _Recorder()

    class LinearExplainer:
        def __init__(self, *args, **kwargs):
            if fail_with is not None:
                raise fail_with
            rec.explainer_args = args
            rec.explainer_kwargs = kwargs

        def __call__(self, X):
            rec.explained = np.asarray(X)
            return "shap-values"

    def beeswarm(values, **kwargs):
        assert values == "shap-values"
        rec.beeswarm_kwargs = kwargs

    shap = types.ModuleType("shap")
    shap.LinearExplainer = LinearExplainer  # type: ignore[attr-defined]
    shap.plots = types.SimpleNamespace(beeswarm=beeswarm)  # type: ignore[attr-defined]

    def savefig(*args, **kwargs):
        rec.savefig_args = args
        rec.savefig_kwargs = kwargs

    def close():
        rec.closed = True

    pyplot = types.ModuleType("matplotlib.pyplot")
    pyplot.tight_layout = lambda: None  # type: ignore[attr-defined]
    pyplot.savefig = savefig  # type: ignore[attr-defined]
    pyplot.close = close  # type: ignore[attr-defined]
    matplotlib = types.ModuleType("matplotlib")
    matplotlib.pyplot = pyplot  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "shap", shap)
    monkeypatch.setitem(sys.modules, "matplotlib", matplotlib)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    return rec


def test_returns_none_without_creating_output_when_shap_missing(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "shap", None)
    X, y = _training_frame()
    model = RidgeForecastRegressor().fit(X, y)
    target = tmp_path / "nested" / "shap_summary.svg"

    assert write_shap_summary(model, X, target) is None
    assert not target.parent.exists()


@pytest.mark.parametrize("model", [object(), RidgeForecastRegressor()], ids=["no_coef_attr", "unfitted"])
def test_returns_none_for_models_without_coefficients(monkeypatch, tmp_path, model):
    rec = _install_stubs(monkeypatch)
    X, _ = _training_frame()
    target = tmp_path / "nested" / "shap_summary.svg"

    assert write_shap_summary(model, X, target) is None
    assert rec.explainer_args is None
    assert not target.parent.exists()


def test_writes_summary_with_standardised_features(monkeypatch, tmp_path):
    rec = _install_stubs(monkeypatch)
    X, y = _training_frame()
    model = RidgeForecastRegressor().fit(X, y)
    target = tmp_path / "reports" / "shap_summary.svg"

    result = write_shap_summary(model, X, str(target))

    assert result == target
    assert isinstance(result, Path)
    assert target.parent.is_dir()

    expected_scaled = (X.to_numpy(dtype=float) - model.mean_) / model.scale_
    (coef, intercept), background = rec.explainer_args[0], rec.explainer_args[1]
    np.testing.assert_allclose(coef, model.coef_)
    assert intercept == model.intercept_
    np.testing.assert_allclose(background, expected_scaled)
    np.testing.assert_allclose(rec.explained, expected_scaled)
    assert rec.explainer_kwargs == {"feature_names": ["lag_1", "lag_2", "hour"]}

    assert rec.beeswarm_kwargs == {"show": False, "max_display": 12}
    assert rec.savefig_args == (target,)
    assert rec.savefig_kwargs == {"dpi": 140}
    assert rec.closed


def test_warns_and_returns_none_when_explainer_fails(monkeypatch, tmp_path):
    rec = _install_stubs(monkeypatch, fail_with=RuntimeError("explainer exploded"))
    X, y = _training_frame()
    model = RidgeForecastRegressor().fit(X, y)
    target = tmp_path / "shap_summary.svg"

    with pytest.warns(UserWarning, match="SHAP summary skipped: explainer exploded"):
        assert write_shap_summary(model, X, target) is None
    assert rec.savefig_args is None
