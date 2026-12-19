import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def prepare_data(data: pd.DataFrame):
    df = data.copy()
    X = df.drop(["game_id", "title", "revenue_musd"], axis = 1)
    y = df["revenue_musd"]

    X = pd.get_dummies(data = X, columns = ["genre"], drop_first = True, dtype = "int")
    y = np.log(y)

    #X["wishlist_trailer_ratio"] = X["trailer_views_k"] / X["wishlists_k"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.20, random_state = 42, shuffle = True)

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    df = pd.read_csv(r"data\steam_game_hits_pre_release.csv")
    print(prepare_data(df))