import argparse
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

from src.data_prep import prepare_data


def run_optimization(model_version: int = 2, n_trials: int = 80):
    include_metacritic = model_version == 2
    df = pd.read_csv(r"data\steam_game_hits.csv")
    X, _, y, _ = prepare_data(df, include_metacritic=include_metacritic)
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    print(
        f"Starting Optuna optimization for Model {model_version} "
        f"(include_metacritic={include_metacritic}, shape={X.shape}, n_trials={n_trials})"
    )

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
            "gamma": trial.suggest_float("gamma", 1e-4, 5.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 20.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": 1,
            "n_estimators": 1500,
            "early_stopping_rounds": 30,
        }

        r2_scores = []
        best_iters = []
        for step, (train_idx, val_idx) in enumerate(kfold.split(X)):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

            model = XGBRegressor(**params)
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )

            preds = model.predict(X_val)
            r2_scores.append(r2_score(y_val, preds))
            best_iters.append(model.best_iteration + 1)

            trial.report(float(np.mean(r2_scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr("best_n_estimators", int(np.mean(best_iters)))
        return float(np.mean(r2_scores))

    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=20)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=20, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, n_jobs=4)

    best_n_estimators = study.best_trial.user_attrs["best_n_estimators"]
    best_params = {"n_estimators": best_n_estimators, **study.best_params}

    print(f"\nModel {model_version} Best CV R2: {study.best_value:.6f}")
    print(f"Model {model_version} Best n_estimators: {best_n_estimators}")
    print(f"Model {model_version} Best params: {best_params}")
    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optuna hyperparameter tuning for Steam revenue models.")
    parser.add_argument("--model", type=int, choices=[1, 2], default=2, help="1=Pre-Launch, 2=+metacritic_score")
    parser.add_argument("--n-trials", type=int, default=80, help="Number of Optuna trials")
    args = parser.parse_args()
    run_optimization(model_version=args.model, n_trials=args.n_trials)
