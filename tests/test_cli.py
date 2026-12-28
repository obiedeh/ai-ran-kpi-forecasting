"""Tests for the ``ai-ran-kpi-forecasting`` command line interface.

The CLI is driven in-process through ``ai_ran_kpi_forecasting.cli.main`` with an
explicit argument list, so pytest's own arguments never reach the parser. The
forecast run uses the 48-row sample telemetry shipped in ``data/`` and writes
only to a temporary directory; it finishes in well under a second.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ai_ran_kpi_forecasting.cli import build_parser, main

_SAMPLE_CSV = Path(__file__).parent.parent / "data" / "ran_kpi_sample.csv"
_SUBCOMMANDS = ("forecast", "run-sample", "generate-synthetic", "scenario-demo", "portal", "publish")


def test_top_level_help_lists_every_subcommand(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])

    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "AI-RAN KPI forecasting and report generation." in out
    for name in _SUBCOMMANDS:
        assert name in out


def test_forecast_help_lists_its_options(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["forecast", "--help"])

    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    for option in ("--data", "--dataset-type", "--cell-id", "--kpi-col", "--horizon", "--lags", "--output-dir"):
        assert option in out


def test_forecast_requires_data_argument(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["forecast"])

    assert excinfo.value.code == 2
    assert "--data" in capsys.readouterr().err


def test_parser_defaults_for_forecast():
    args = build_parser().parse_args(["forecast", "--data", "x.csv"])

    assert args.dataset_type == "generic"
    assert args.aggregate == "hourly"
    assert args.horizon == 24
    assert args.lags == "1,2,3,6,12"
    assert args.test_size == 0.2
    assert args.random_state == 42


def test_forecast_on_sample_data_writes_report_bundle(tmp_path, capsys):
    output_dir = tmp_path / "report"

    code = main(
        [
            "forecast",
            "--data",
            str(_SAMPLE_CSV),
            "--cell-id",
            "CELL_001",
            "--kpi-col",
            "prb_dl_util",
            "--horizon",
            "6",
            "--output-dir",
            str(output_dir),
        ]
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "Cell: CELL_001" in out
    assert "Target KPI: prb_dl_util" in out
    assert "Model: " in out
    assert "RMSE: " in out

    for name in (
        "prb_dl_util_forecast.csv",
        "prb_dl_util_holdout.csv",
        "metrics.json",
        "metrics_summary.md",
        "prb_dl_util_forecast.svg",
        "feature_importance.csv",
    ):
        assert (output_dir / name).is_file(), name

    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert {"rmse", "mae", "mape"} <= set(metrics)
    assert metrics["rmse"] >= 0.0
    forecast = pd.read_csv(output_dir / "prb_dl_util_forecast.csv")
    assert len(forecast) == 6


def test_generate_synthetic_writes_requested_rows(tmp_path, capsys):
    output = tmp_path / "synthetic" / "telemetry.csv"

    code = main(["generate-synthetic", "--output", str(output), "--cells", "2", "--periods", "12", "--seed", "3"])

    assert code == 0
    assert f"Wrote 24 rows to {output}" in capsys.readouterr().out
    df = pd.read_csv(output)
    assert len(df) == 24
    assert sorted(df["cell_id"].unique()) == ["CELL_001", "CELL_002"]
