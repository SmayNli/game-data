import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ID_AND_TARGET_COLS = ["game_id", "title", "revenue_musd"]
POST_LAUNCH_LEAKAGE_COLS = [
    "steam_positive_pct",
    "num_reviews",
    "owners_k",
    "peak_concurrent_players",
    "hit",
]
LOG_FEATURE_COLS = [
    "wishlists_k",
    "trailer_views_k",
    "team_size",
    "file_size_gb",
    "price_usd",
]


def prepare_data(data: pd.DataFrame, include_metacritic: bool = False):
    df = data.copy()
    drop_cols = ID_AND_TARGET_COLS + POST_LAUNCH_LEAKAGE_COLS
    if not include_metacritic:
        drop_cols = drop_cols + ["metacritic_score"]

    X = df.drop(columns=drop_cols, errors="ignore")
    y = np.log(df["revenue_musd"])

    if include_metacritic:
        assert "metacritic_score" in X.columns, (
            "metacritic_score must be present when include_metacritic=True"
        )
    else:
        assert "metacritic_score" not in X.columns, (
            "metacritic_score must be excluded for Model 1 (pre-launch)"
        )

    leaked = [col for col in POST_LAUNCH_LEAKAGE_COLS if col in X.columns]
    assert not leaked, f"Post-launch leakage columns detected in X: {leaked}"

    X = pd.get_dummies(data=X, columns=["genre"], drop_first=True, dtype="int")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, shuffle=True
    )

    return X_train, X_test, y_train, y_test


def add_log_features(X: pd.DataFrame) -> pd.DataFrame:
    X_feat = X.copy()
    for col in LOG_FEATURE_COLS:
        if col in X_feat.columns:
            X_feat[f"log_{col}"] = np.log1p(X_feat[col])
    if "price_usd" in X_feat.columns:
        X_feat["is_f2p"] = (X_feat["price_usd"] == 0).astype(int)
    return X_feat


if __name__ == "__main__":
    df = pd.read_csv(r"data\steam_game_hits.csv")
    X_tr1, X_te1, y_tr1, y_te1 = prepare_data(df, include_metacritic=False)
    X_tr2, X_te2, y_tr2, y_te2 = prepare_data(df, include_metacritic=True)
    print(f"Model 1 shapes: train={X_tr1.shape}, test={X_te1.shape}")
    print(f"Model 2 shapes: train={X_tr2.shape}, test={X_te2.shape}")
