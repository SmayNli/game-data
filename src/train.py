import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from xgboost import XGBRegressor

from src.data_prep import add_log_features, prepare_data

MODEL1_PARAMS = {
    "n_estimators": 349,
    "learning_rate": 0.04260045635399053,
    "max_depth": 2,
    "min_child_weight": 9.980456077926725,
    "gamma": 0.0025686660224999566,
    "subsample": 0.581142253046985,
    "colsample_bytree": 0.9397359256152407,
    "reg_alpha": 0.0007163655746802072,
    "reg_lambda": 2.0951757253211922,
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}

MODEL2_PARAMS = {
    "n_estimators": 409,
    "learning_rate": 0.06313752997967975,
    "max_depth": 2,
    "min_child_weight": 10.364719126587373,
    "gamma": 0.11521430408770346,
    "subsample": 0.6294727564478538,
    "colsample_bytree": 0.45618619420149026,
    "reg_alpha": 0.0024552757807091625,
    "reg_lambda": 7.736525721319387,
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}


def compute_metrics(y_train, tr_preds, y_test, te_preds) -> dict:
    y_test_arr = np.asarray(y_test)
    te_preds_arr = np.asarray(te_preds)
    y_train_arr = np.asarray(y_train)
    tr_preds_arr = np.asarray(tr_preds)

    abs_log_err = np.abs(te_preds_arr - y_test_arr)
    y_true_m = np.exp(y_test_arr)
    y_pred_median = np.exp(te_preds_arr)
    ratio = y_pred_median / y_true_m

    smearing_factor = float(np.mean(np.exp(y_train_arr - tr_preds_arr)))
    y_pred_smearing = y_pred_median * smearing_factor

    return {
        "train_r2": float(r2_score(y_train_arr, tr_preds_arr)),
        "test_r2": float(r2_score(y_test_arr, te_preds_arr)),
        "log_rmse": float(root_mean_squared_error(y_test_arr, te_preds_arr)),
        "log_mae": float(mean_absolute_error(y_test_arr, te_preds_arr)),
        "median_mult_err": float(np.exp(np.median(abs_log_err))),
        "within_1_5x": float(np.mean((ratio >= 1 / 1.5) & (ratio <= 1.5)) * 100),
        "within_2x": float(np.mean((ratio >= 0.5) & (ratio <= 2.0)) * 100),
        "within_3x": float(np.mean((ratio >= 1 / 3.0) & (ratio <= 3.0)) * 100),
        "spearman": float(spearmanr(y_true_m, y_pred_median).statistic),
        "smearing_factor": smearing_factor,
        "dollar_mae_median": float(mean_absolute_error(y_true_m, y_pred_median)),
        "dollar_rmse_smearing": float(root_mean_squared_error(y_true_m, y_pred_smearing)),
        "dollar_r2_smearing": float(r2_score(y_true_m, y_pred_smearing)),
    }


def evaluate_cv(model, X, y, kfold):
    result = cross_validate(
        estimator=model,
        X=X,
        y=y,
        scoring=["neg_root_mean_squared_error", "r2"],
        cv=kfold,
    )
    cv_rmse = float((-result["test_neg_root_mean_squared_error"]).mean())
    cv_r2 = float(result["test_r2"].mean())
    return cv_rmse, cv_r2


def train(model, X, y):
    model.fit(X, y)
    return model


def run_benchmarks():
    df = pd.read_csv(r"data\steam_game_hits.csv")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    X_tr1, X_te1, y_tr1, y_te1 = prepare_data(df, include_metacritic=False)
    X_tr2, X_te2, y_tr2, y_te2 = prepare_data(df, include_metacritic=True)

    X_tr1_log, X_te1_log = add_log_features(X_tr1), add_log_features(X_te1)
    X_tr2_log, X_te2_log = add_log_features(X_tr2), add_log_features(X_te2)

    specs = [
        ("Model 1 - XGB Baseline", XGBRegressor(random_state=42, n_jobs=-1), X_tr1, X_te1, y_tr1, y_te1),
        ("Model 1 - XGB Tuned", XGBRegressor(**MODEL1_PARAMS), X_tr1, X_te1, y_tr1, y_te1),
        ("Model 1 - Ridge + LogFeat", Ridge(alpha=10.0), X_tr1_log, X_te1_log, y_tr1, y_te1),
        ("Model 2 - XGB Tuned", XGBRegressor(**MODEL2_PARAMS), X_tr2, X_te2, y_tr2, y_te2),
        ("Model 2 - Ridge + LogFeat", Ridge(alpha=10.0), X_tr2_log, X_te2_log, y_tr2, y_te2),
    ]

    results = []
    for name, est, X_tr, X_te, y_tr, y_te in specs:
        cv_rmse, cv_r2 = evaluate_cv(est, X_tr, y_tr, kfold)
        est.fit(X_tr, y_tr)
        tr_preds = est.predict(X_tr)
        te_preds = est.predict(X_te)
        m = compute_metrics(y_tr, tr_preds, y_te, te_preds)
        m.update({"model": name, "cv_rmse": cv_rmse, "cv_r2": cv_r2})
        results.append(m)

    cols = [
        "model",
        "cv_rmse",
        "cv_r2",
        "log_rmse",
        "test_r2",
        "median_mult_err",
        "within_2x",
        "spearman",
        "smearing_factor",
        "dollar_mae_median",
        "dollar_rmse_smearing",
        "dollar_r2_smearing",
    ]
    summary = pd.DataFrame(results)[cols]
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return results


if __name__ == "__main__":
    run_benchmarks()
