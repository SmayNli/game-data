import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import cross_validate
from data_prep import prepare_data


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
    X_train, _, y_train, _ = prepare_data(df)
    model = XGBRegressor()

    evaluate(model, X_train, y_train)
    #model = train(model, X_train, y_train)