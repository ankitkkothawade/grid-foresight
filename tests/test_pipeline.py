from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import Grid_foresight_step1_data_pull as step1
import Grid_foresight_step2_eda_baseline as step2
import Grid_foresight_step3_forecasting_models as step3

REPO_ROOT = Path(__file__).resolve().parent.parent


# --- Data loading -----------------------------------------------------------

def test_load_local_csvs_concatenates_raw_files_and_skips_own_output(tmp_path):
    pd.DataFrame({"SETTLEMENT_PERIOD": [1, 2], "ND": [100, 200]}).to_csv(tmp_path / "demanddata_2021.csv", index=False)
    pd.DataFrame({"SETTLEMENT_PERIOD": [3], "ND": [300]}).to_csv(tmp_path / "demanddata_2022.csv", index=False)
    # Step 1's own previous output must not be re-ingested as another raw file.
    pd.DataFrame({"SETTLEMENT_PERIOD": [9], "ND": [999]}).to_csv(tmp_path / step1.OUTPUT_FILENAME, index=False)

    df = step1.load_local_csvs(tmp_path, single_file=None)

    assert df["ND"].tolist() == [100, 200, 300]


def test_load_local_csvs_raises_when_folder_has_no_csvs(tmp_path):
    with pytest.raises(FileNotFoundError):
        step1.load_local_csvs(tmp_path, single_file=None)


# --- Feature creation -------------------------------------------------------

def test_calendar_features_encode_half_hours_and_weekends():
    df = pd.DataFrame({"datetime": pd.to_datetime(["2025-03-14 13:30", "2025-03-15 00:00"]), "ND": [1.0, 2.0]})

    out = step3.make_calendar_features(df)

    assert out["hour"].tolist() == [13.5, 0.0]
    assert out["day_of_week"].tolist() == [4, 5]  # Friday, Saturday
    assert out["is_weekend"].tolist() == [0, 1]
    assert out["month"].tolist() == [3, 3]


def test_lag_features_look_back_exactly_one_day_and_one_week(demand_factory):
    df = demand_factory(days=10)

    out = step3.make_lag_features(df)

    assert out["lag_1day"].iloc[:48].isna().all()
    assert out["lag_1week"].iloc[:336].isna().all()
    assert out["lag_1day"].iloc[100] == df["ND"].iloc[100 - 48]
    assert out["lag_1week"].iloc[400] == df["ND"].iloc[400 - 336]
    # Each lag value is the demand at exactly that calendar offset.
    row = out.iloc[400]
    prev_week = df.loc[df["datetime"] == row["datetime"] - pd.Timedelta(days=7), "ND"].item()
    assert row["lag_1week"] == prev_week


# --- Metric -----------------------------------------------------------------

def test_mape_matches_hand_calculation_and_skips_zero_actuals():
    actual = pd.Series([100.0, 200.0, 0.0], index=[10, 11, 12])
    predicted = np.array([110.0, 180.0, 5.0])

    # |100-110|/100 = 0.10, |200-180|/200 = 0.10, zero-actual row excluded.
    assert step3.mape(actual, predicted) == pytest.approx(10.0)


# --- Time-based split -------------------------------------------------------

def test_walk_forward_folds_never_train_on_future_data(demand_factory):
    df = demand_factory(days=120)

    folds = step3.get_fold_splits(df)

    assert len(folds) == step3.N_FOLDS
    for train, test in folds:
        assert train["datetime"].max() < test["datetime"].min()
        span = test["datetime"].max() - test["datetime"].min()
        assert span < pd.Timedelta(days=step3.TEST_DAYS)
    test_starts = [test["datetime"].min() for _, test in folds]
    assert test_starts == sorted(test_starts)
    for (_, earlier), (_, later) in zip(folds, folds[1:]):
        assert earlier["datetime"].max() < later["datetime"].min()  # no overlap


def test_seasonal_naive_baseline_is_perfect_on_exactly_weekly_data(demand_factory):
    df = demand_factory(days=60)  # no noise: every week repeats exactly

    assert step2.seasonal_naive_baseline(df, test_days=14) == pytest.approx(0.0)


# --- Model ------------------------------------------------------------------

def test_xgboost_fold_beats_naive_on_noisy_seasonal_data(demand_factory):
    df = demand_factory(days=70, noise=400, seed=1)
    train, test = step3.get_fold_splits(df)[-1]

    xgb_mape = step3.evaluate_xgboost(train, test)
    naive_mape = step3.evaluate_naive(train, test)

    assert np.isfinite(xgb_mape)
    assert 0 < xgb_mape < naive_mape


def test_xgboost_predict_returns_one_value_per_test_row(demand_factory, monkeypatch):
    df = demand_factory(days=70, noise=200)
    train, test = step3.get_fold_splits(df)[-1]
    seen = {}
    real_predict = step3.xgb.XGBRegressor.predict

    def spy(self, X, *args, **kwargs):
        preds = real_predict(self, X, *args, **kwargs)
        seen["n_rows"], seen["shape"], seen["finite"] = len(X), preds.shape, np.isfinite(preds).all()
        return preds

    monkeypatch.setattr(step3.xgb.XGBRegressor, "predict", spy)
    step3.evaluate_xgboost(train, test)

    assert seen["n_rows"] == len(test)
    assert seen["shape"] == (len(test),)
    assert seen["finite"]


# --- Known data-cleaning bug (documented, not hidden) -----------------------

@pytest.mark.xfail(
    strict=True,
    reason="Step 1 builds datetime as date + (period-1)*30min, which ignores BST "
    "clock changes: 46-period days leave 1.5h gaps and 50-period days collide "
    "with the next day and get dropped as duplicates. Row-based lags then "
    "misalign around clock changes.",
)
def test_committed_dataset_is_evenly_half_hourly():
    df = pd.read_csv(REPO_ROOT / "data" / "raw" / "demand_combined.csv", usecols=["datetime"], parse_dates=["datetime"])

    assert df["datetime"].is_monotonic_increasing
    assert not df["datetime"].duplicated().any()
    assert (df["datetime"].diff().dropna() == pd.Timedelta(minutes=30)).all()
