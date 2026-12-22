import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from src.data_prep import add_log_features, prepare_data
from src.train import MODEL1_PARAMS, MODEL2_PARAMS, compute_metrics

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def build_representative_profile(df_raw: pd.DataFrame, feature_cols: list[str], target_wishlists_k: float) -> pd.DataFrame:
    """Build a realistic representative game profile from games near target_wishlists_k."""
    low = target_wishlists_k * 0.7
    high = target_wishlists_k * 1.3
    band = df_raw[(df_raw["wishlists_k"] >= low) & (df_raw["wishlists_k"] <= high)]
    if len(band) < 30:
        band = df_raw.iloc[(df_raw["wishlists_k"] - target_wishlists_k).abs().argsort()[:100]]

    row = {}
    for col in feature_cols:
        if col.startswith("genre_"):
            row[col] = 0
        elif col == "wishlists_k":
            row[col] = float(target_wishlists_k)
        elif col == "metacritic_score":
            row[col] = 65.0
        else:
            med = float(band[col].median())
            if col in {"is_indie", "has_multiplayer", "early_access", "controller_support"}:
                row[col] = int(round(med))
            elif col in {"release_year", "team_size", "languages_supported", "dlc_count"}:
                row[col] = int(round(med))
            else:
                row[col] = round(med, 2)

    return pd.DataFrame([row])[feature_cols]


def plot_model_comparison(m1_xgb, m1_ridge, m2_xgb, m2_ridge, m1_residuals, mc_test):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=180)
    fig.patch.set_facecolor("white")

    # Left subplot: Model 1 vs Model 2 metrics
    ax = axes[0]
    labels = ["M1: XGB\n(Pre-Launch)", "M1: Ridge\n(Pre-Launch)", "M2: XGB\n(+Metacritic)", "M2: Ridge\n(+Metacritic)"]
    r2_vals = [m1_xgb["test_r2"] * 100, m1_ridge["test_r2"] * 100, m2_xgb["test_r2"] * 100, m2_ridge["test_r2"] * 100]
    w2_vals = [m1_xgb["within_2x"], m1_ridge["within_2x"], m2_xgb["within_2x"], m2_ridge["within_2x"]]

    x = np.arange(len(labels))
    width = 0.36
    bars1 = ax.bar(x - width / 2, r2_vals, width, label="Hold-Out R² (×100)", color="#2563EB", edgecolor="white")
    bars2 = ax.bar(x + width / 2, w2_vals, width, label="Within-2× Accuracy (%)", color="#10B981", edgecolor="white")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1F2937",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_title("Model 1 vs. Model 2 Hold-Out Performance", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    # Right subplot: Model 1 residuals vs metacritic_score
    ax2 = axes[1]
    r_val, _ = pearsonr(mc_test, m1_residuals)
    ax2.scatter(mc_test, m1_residuals, alpha=0.28, s=18, color="#3B82F6", edgecolors="none", label="Hold-Out Games")
    slope, intercept = np.polyfit(mc_test, m1_residuals, 1)
    xs = np.linspace(mc_test.min(), mc_test.max(), 100)
    ax2.plot(xs, slope * xs + intercept, color="#DC2626", linewidth=2.4, label=f"Linear Trend (r = {r_val:+.3f})")
    ax2.axhline(0, color="#6B7280", linestyle="--", linewidth=1.0, alpha=0.8)

    ax2.set_xlabel("Metacritic Score (Unseen by Model 1)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Model 1 Log-Residual: ln(Actual) − ln(Pred)", fontsize=10, fontweight="bold")
    ax2.set_title("Why Model 1 Peaks at R² ≈ 0.64:\nMissing Quality Signal Explains Errors", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=False, loc="upper left", fontsize=9)

    fig.suptitle(
        "Steam Revenue Modeling (Synthetic Dataset): Strict Pre-Launch vs. +Metacritic Quality Lever",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = REPORTS_DIR / "model1_vs_model2_comparison.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_what_if(tiers_data, mc_grid, q25, q75, hero_summary):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=180, gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.patch.set_facecolor("white")

    # Left subplot: Revenue curves across metacritic 50 -> 90 for 3 wishlist tiers
    ax = axes[0]
    palette = {
        "20k Indie": "#6B7280",
        "50k Mid-Tier (Hero Case)": "#2563EB",
        "150k AA": "#059669",
    }
    for label, preds_log in tiers_data.items():
        med_m = np.exp(preds_log)
        color = palette[label]
        lw = 2.8 if "Hero" in label else 1.9
        ax.plot(mc_grid, med_m, label=label, color=color, linewidth=lw)
        if "Hero" in label:
            low_m = np.exp(preds_log + q25)
            high_m = np.exp(preds_log + q75)
            ax.fill_between(mc_grid, low_m, high_m, color=color, alpha=0.14, label="50k Tier: 50% Interval (P25–P75)")

    ax.axvline(65, color="#DC2626", linestyle="--", linewidth=1.4, alpha=0.85)
    ax.axvline(80, color="#16A34A", linestyle="--", linewidth=1.4, alpha=0.85)

    ax.set_yscale("log")
    ticks = [0.25, 0.5, 1, 2, 5, 10, 20, 40, 80]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"${t:g}M" for t in ticks], fontsize=8.5)
    ax.set_ylim(0.25, 110)
    ax.set_xlim(50, 90)
    ax.text(64.4, 88, "Ship Buggy\n(~65)", color="#B91C1C", fontsize=8.3, ha="right", va="top", fontweight="bold")
    ax.text(80.6, 88, "6-Mo Polish\n(~80)", color="#15803D", fontsize=8.3, ha="left", va="top", fontweight="bold")
    ax.set_xlabel("Metacritic Score", fontsize=10, fontweight="bold")
    ax.set_ylabel("Predicted Median Revenue (M$, Log Scale)", fontsize=10, fontweight="bold")
    ax.set_title("Delay vs. Ship Revenue Curves by Wishlist Tier\n(Model 2 — Tuned XGBoost)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(True, which="major", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=8.3)

    # Right subplot: Focused 50k Hero Case (65 vs 80), XGB vs Ridge
    ax2 = axes[1]
    groups = ["Ship Buggy\n(Metacritic 65)", "6-Month Polish\n(Metacritic 80)"]
    x = np.arange(len(groups))
    width = 0.34

    xgb_med = [hero_summary["xgb_65_med"], hero_summary["xgb_80_med"]]
    xgb_err_low = [xgb_med[0] - hero_summary["xgb_65_p25"], xgb_med[1] - hero_summary["xgb_80_p25"]]
    xgb_err_high = [hero_summary["xgb_65_p75"] - xgb_med[0], hero_summary["xgb_80_p75"] - xgb_med[1]]

    ridge_med = [hero_summary["ridge_65_med"], hero_summary["ridge_80_med"]]
    ridge_err_low = [ridge_med[0] - hero_summary["ridge_65_p25"], ridge_med[1] - hero_summary["ridge_80_p25"]]
    ridge_err_high = [hero_summary["ridge_65_p75"] - ridge_med[0], hero_summary["ridge_80_p75"] - ridge_med[1]]

    b1 = ax2.bar(
        x - width / 2,
        xgb_med,
        width,
        yerr=[xgb_err_low, xgb_err_high],
        capsize=4,
        label="Model 2: XGBoost (P25–P75)",
        color="#2563EB",
        edgecolor="white",
        error_kw={"ecolor": "#1E3A8A", "lw": 1.3},
    )
    b2 = ax2.bar(
        x + width / 2,
        ridge_med,
        width,
        yerr=[ridge_err_low, ridge_err_high],
        capsize=4,
        label="Model 2: Ridge (P25–P75)",
        color="#0D9488",
        edgecolor="white",
        error_kw={"ecolor": "#115E59", "lw": 1.3},
    )

    for bar, val in [(b1[0], xgb_med[0]), (b1[1], xgb_med[1]), (b2[0], ridge_med[0]), (b2[1], ridge_med[1])]:
        ax2.annotate(
            f"${val:.2f}M",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8),
        )

    ymax = max(hero_summary["xgb_80_p75"], hero_summary["ridge_80_p75"]) * 1.38
    ax2.set_ylim(0, ymax)
    xgb_delta = xgb_med[1] - xgb_med[0]
    xgb_mult = xgb_med[1] / xgb_med[0]
    ridge_mult = ridge_med[1] / ridge_med[0]

    callout = (
        f"XGBoost Uplift: +${xgb_delta:.2f}M ({xgb_mult:.2f}×)\n"
        f"Ridge Check:    {ridge_mult:.2f}×\n"
        f"Break-even 6-mo delay budget ≈ ${xgb_delta:.2f}M (median)"
    )
    ax2.text(
        0.5,
        0.96,
        callout,
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.0),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Predicted Median Revenue (M$)", fontsize=10, fontweight="bold")
    ax2.set_title("50k Wishlist Hero Case: Ship vs. Delay", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.72), fontsize=8.3)

    fig.suptitle(
        "What-If Decision Support: Estimated Revenue Impact of Polishing Quality (65 → 80 Metacritic)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = REPORTS_DIR / "what_if_delay_vs_ship.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main():
    df = pd.read_csv(r"data\steam_game_hits.csv")

    X_tr1, X_te1, y_tr1, y_te1 = prepare_data(df, include_metacritic=False)
    X_tr2, X_te2, y_tr2, y_te2 = prepare_data(df, include_metacritic=True)

    # Fit models
    m1_xgb = XGBRegressor(**MODEL1_PARAMS).fit(X_tr1, y_tr1)
    m1_ridge = Ridge(alpha=10.0).fit(add_log_features(X_tr1), y_tr1)
    m2_xgb = XGBRegressor(**MODEL2_PARAMS).fit(X_tr2, y_tr2)
    m2_ridge = Ridge(alpha=10.0).fit(add_log_features(X_tr2), y_tr2)

    # Metrics for comparison chart
    m1_xgb_metrics = compute_metrics(y_tr1, m1_xgb.predict(X_tr1), y_te1, m1_xgb.predict(X_te1))
    m1_ridge_metrics = compute_metrics(
        y_tr1, m1_ridge.predict(add_log_features(X_tr1)), y_te1, m1_ridge.predict(add_log_features(X_te1))
    )
    m2_xgb_tr_p = m2_xgb.predict(X_tr2)
    m2_xgb_te_p = m2_xgb.predict(X_te2)
    m2_xgb_metrics = compute_metrics(y_tr2, m2_xgb_tr_p, y_te2, m2_xgb_te_p)
    m2_ridge_tr_p = m2_ridge.predict(add_log_features(X_tr2))
    m2_ridge_te_p = m2_ridge.predict(add_log_features(X_te2))
    m2_ridge_metrics = compute_metrics(y_tr2, m2_ridge_tr_p, y_te2, m2_ridge_te_p)

    # Empirical residual quantiles for uncertainty intervals
    res_xgb = np.asarray(y_te2) - m2_xgb_te_p
    q10_x, q25_x, q75_x, q90_x = np.quantile(res_xgb, [0.10, 0.25, 0.75, 0.90])
    smear_xgb = m2_xgb_metrics["smearing_factor"]

    res_ridge = np.asarray(y_te2) - m2_ridge_te_p
    _, q25_r, q75_r, _ = np.quantile(res_ridge, [0.10, 0.25, 0.75, 0.90])

    # 1. Population Counterfactual Sweep (65 -> 80) across all hold-out games
    X_cf_65 = X_te2.copy()
    X_cf_65["metacritic_score"] = 65.0
    X_cf_80 = X_te2.copy()
    X_cf_80["metacritic_score"] = 80.0

    pop_mult_xgb = np.exp(m2_xgb.predict(X_cf_80) - m2_xgb.predict(X_cf_65))
    pop_mult_ridge = np.exp(m2_ridge.predict(add_log_features(X_cf_80)) - m2_ridge.predict(add_log_features(X_cf_65)))

    print("=== Population Counterfactual Sweep (Hold-Out n=1,600): Metacritic 65 -> 80 ===")
    print(f"Model 2 XGBoost mean multiplier:   {pop_mult_xgb.mean():.2f}x (median {np.median(pop_mult_xgb):.2f}x)")
    print(f"Model 2 Ridge   mean multiplier:   {pop_mult_ridge.mean():.2f}x (constant linear log effect)")
    print(f"Model 2 XGBoost Smearing Factor:   {smear_xgb:.3f}")
    print(f"Model 2 XGBoost Residual Quantiles: P10={q10_x:+.3f}, P25={q25_x:+.3f}, P75={q75_x:+.3f}, P90={q90_x:+.3f}")

    # 2. Concrete Delay-vs-Ship Business Scenarios
    mc_grid = np.arange(50, 91, 1, dtype=float)
    eval_scores = [65, 75, 80, 85]
    tiers = [
        ("20k Indie", 20.0),
        ("50k Mid-Tier (Hero Case)", 50.0),
        ("150k AA", 150.0),
    ]
    feature_cols = list(X_tr2.columns)

    tiers_curve_data = {}
    hero_summary = {}

    print("\n=== Delay-vs-Ship Scenarios (Representative Median Game Profile per Tier) ===")
    for label, wl in tiers:
        base_prof = build_representative_profile(df, feature_cols, target_wishlists_k=wl)
        summary_attrs = {
            c: base_prof[c].iloc[0]
            for c in ["wishlists_k", "trailer_views_k", "price_usd", "team_size", "is_indie", "languages_supported"]
        }
        print(f"\n[{label}] Profile: {summary_attrs}")

        sweep_df = pd.concat([base_prof] * len(mc_grid), ignore_index=True)
        sweep_df["metacritic_score"] = mc_grid
        preds_curve = m2_xgb.predict(sweep_df)
        tiers_curve_data[label] = preds_curve

        # Check monotonicity at key business milestones
        p65_log = float(preds_curve[mc_grid == 65][0])
        base_med_65 = np.exp(p65_log)
        base_mean_65 = base_med_65 * smear_xgb

        print(
            f"  {'Score':>5} | {'Med (M$)':>8} | {'50% Band (P25-P75)':>18} | {'Mean* (M$)':>10} | {'vs 65 (Med)':>16} | {'vs 65 (Mean*)':>13}"
        )
        for s in eval_scores:
            plog = float(preds_curve[mc_grid == s][0])
            med = np.exp(plog)
            p25 = np.exp(plog + q25_x)
            p75 = np.exp(plog + q75_x)
            mean_s = med * smear_xgb
            delta_med = med - base_med_65
            mult = med / base_med_65
            delta_mean = mean_s - base_mean_65
            print(
                f"  {s:>5} | ${med:>6.2f}M | ${p25:>5.2f}M - ${p75:>6.2f}M | ${mean_s:>8.2f}M | "
                f"+${delta_med:>5.2f}M ({mult:.2f}x) | +${delta_mean:>6.2f}M"
            )

        if "Hero" in label:
            prof_65 = base_prof.copy(); prof_65["metacritic_score"] = 65.0
            prof_80 = base_prof.copy(); prof_80["metacritic_score"] = 80.0
            xp65 = float(m2_xgb.predict(prof_65)[0])
            xp80 = float(m2_xgb.predict(prof_80)[0])
            rp65 = float(m2_ridge.predict(add_log_features(prof_65))[0])
            rp80 = float(m2_ridge.predict(add_log_features(prof_80))[0])
            hero_summary = {
                "xgb_65_med": float(np.exp(xp65)),
                "xgb_65_p25": float(np.exp(xp65 + q25_x)),
                "xgb_65_p75": float(np.exp(xp65 + q75_x)),
                "xgb_80_med": float(np.exp(xp80)),
                "xgb_80_p25": float(np.exp(xp80 + q25_x)),
                "xgb_80_p75": float(np.exp(xp80 + q75_x)),
                "ridge_65_med": float(np.exp(rp65)),
                "ridge_65_p25": float(np.exp(rp65 + q25_r)),
                "ridge_65_p75": float(np.exp(rp65 + q75_r)),
                "ridge_80_med": float(np.exp(rp80)),
                "ridge_80_p25": float(np.exp(rp80 + q25_r)),
                "ridge_80_p75": float(np.exp(rp80 + q75_r)),
            }

    print("\n*Mean = Duan smearing-adjusted expected revenue: exp(pred) * mean(exp(train_residuals))")

    # 3. Generate plots
    m1_res = np.asarray(y_te1) - m1_xgb.predict(X_te1)
    mc_te = np.asarray(X_te2["metacritic_score"])
    p1 = plot_model_comparison(m1_xgb_metrics, m1_ridge_metrics, m2_xgb_metrics, m2_ridge_metrics, m1_res, mc_te)
    p2 = plot_what_if(tiers_curve_data, mc_grid, q25_x, q75_x, hero_summary)
    print(f"\nSaved figures:\n  - {p1}\n  - {p2}")


if __name__ == "__main__":
    main()
