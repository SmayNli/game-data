import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import cross_validate
from src.data_prep import prepare_data
from sklearn.metrics import root_mean_squared_error, r2_score

params = {'n_estimators': 349,
          'learning_rate': 0.04260045635399053,
          'max_depth': 2,
          'min_child_weight': 9.980456077926725,
          'gamma': 0.0025686660224999566,
          'subsample': 0.581142253046985,
          'colsample_bytree': 0.9397359256152407,
          'reg_alpha': 0.0007163655746802072,
          'reg_lambda': 2.0951757253211922}

def evaluate(model, X, y):
    result = cross_validate(estimator = model, X = X, y = y,
                   scoring=["neg_root_mean_squared_error", "r2"],
                   cv = 5)

    rmse, r2 = result.get("test_neg_root_mean_squared_error") * -1, result.get("test_r2")

    print(f"RMSE: {rmse.mean()}, R2: {r2.mean()}")

def train(model, X, y):
    model_ = model
    model_.fit(X, y)

    return model


if __name__ == "__main__":
    df = pd.read_csv(r"data\steam_game_hits_pre_release.csv")
    X_train, X_test, y_train, y_test = prepare_data(df)
    model = XGBRegressor(**params)

    #evaluate(model, X_train, y_train)
    model = train(model, X_train, y_train)
    preds = model.predict(X_test)

    print(f"RMSE: {root_mean_squared_error(y_test, preds)}")
    print(f"R2: {r2_score(y_test, preds)}")