# Steam Game Revenue Prediction & Delay-vs-Ship What-If Analysis

A leakage-free, two-model machine learning decision-support project built on **8,000 Steam games** (synthetic dataset) to estimate pre-launch revenue and quantify the financial trade-off between **shipping buggy (~65 Metacritic)** vs. **delaying 6 months for polish (~80 Metacritic)**.

> **Dataset transparency:** The underlying CSV (`data/steam_game_hits.csv`) is a synthetic Steam game dataset (8,000 rows, 0 missing values). This project focuses on disciplined ML methodology: strict post-launch leakage control, linear ceiling benchmarking, log-normal back-transformation (median vs. Duan smearing mean), and counterfactual decision analysis.

---

## Project Framing

1. **Model 1 — Strict Pre-Launch (Baseline Forecast)**  
   Predicts `ln(revenue_musd)` using **only pre-release signals**: `wishlists_k`, `trailer_views_k`, `price_usd`, `genre`, `release_year`, `is_indie`, `team_size`, `has_multiplayer`, `early_access`, `controller_support`, `languages_supported`, `dlc_count`, and `file_size_gb`.

2. **Model 2 — Quality Lever / What-If (`+ metacritic_score`)**  
   Adds `metacritic_score` while keeping all other post-launch outcomes strictly excluded. Designed to answer a concrete publisher/studio question:
   > *"We have 50k wishlists. If we ship buggy around ~65 Metacritic vs. delaying 6 months to polish toward ~80, how much additional revenue should we expect — and what is our break-even delay budget?"*

---

## Data Leakage Policy

Post-launch outcome columns that would leak future sales or reception are **explicitly dropped and enforced with runtime `assert` checks** in [`src/data_prep.py`](src/data_prep.py):

- Excluded from **both** models: `owners_k`, `num_reviews`, `peak_concurrent_players`, `steam_positive_pct`, `hit`
- Excluded from **Model 1 only**: `metacritic_score`
- Target: `y = ln(revenue_musd)` with an 80/20 shuffled split (`train=6,400`, `test=1,600`, `random_state=42`)

---

## Model Benchmarks

All models are evaluated on the exact same 5-fold cross-validation split (`KFold(n_splits=5, shuffle=True, random_state=42)`) and hold-out test set (`n = 1,600`).

| Model | CV log-RMSE | CV R² | Hold-Out log-RMSE | Hold-Out R² | Median Mult. Error | Within-2× Accuracy | Spearman | Dollar R² (Smearing) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1 — XGBoost Baseline** (default) | 1.0819 | 0.5639 | 1.0673 | 0.5890 | 2.03× | 49.3% | 0.7571 | 0.3334 |
| **Model 1 — XGBoost Tuned** (Optuna) | 0.9859 | 0.6379 | 0.9962 | 0.6420 | 1.92× | 52.9% | 0.7910 | 0.3859 |
| **Model 1 — Ridge + Log Features** | 0.9820 | 0.6407 | 0.9905 | 0.6461 | 1.89× | 53.3% | 0.7937 | 0.3895 |
| **Model 2 — XGBoost Tuned** (`+ metacritic_score`) | **0.6822** | **0.8266** | **0.6761** | **0.8351** | **1.57×** | **69.1%** | **0.9073** | **0.6623** |
| **Model 2 — Ridge + Log Features** (`+ metacritic_score`) | **0.6726** | **0.8313** | **0.6650** | **0.8405** | **1.58×** | **69.2%** | **0.9102** | **0.6655** |

### Key Takeaways
- **Information ceiling, not underfitting:** On both Model 1 and Model 2, a regularized linear model (`Ridge(alpha=10.0)` with `log1p` features and `is_f2p`) matches Optuna-tuned XGBoost (`max_depth=2`, `n_estimators=409` for Model 2). Model 1's hold-out residuals correlate strongly (`r = +0.664`) with unseen `metacritic_score`, explaining why strict pre-launch predictions plateau around `R² ≈ 0.64`.
- **Adding quality alone transforms accuracy:** Including only `metacritic_score` reduces log-RMSE from **0.996 → 0.676** (~32% drop), boosts hold-out **R² from 0.642 → 0.835**, raises **±2× accuracy from 52.9% → 69.1%**, and improves rank correlation (**Spearman 0.791 → 0.907**).
- **Log-normal back-transformation:** Because models train on `ln(revenue_musd)`, `exp(ŷ)` returns the conditional **median**, which understates expected revenue on right-skewed hits. Expected **mean** dollar estimates apply Duan's smearing factor (`×1.57` for Model 1 XGB, `×1.23` for Model 2 XGB), reported alongside empirical residual intervals (`P25–P75`, `P10–P90`).

![Model 1 vs Model 2 Comparison](reports/model1_vs_model2_comparison.png)

---

## Delay vs. Ship What-If Analysis (`Metacritic 65 → 80`)

### Population Counterfactual (`n = 1,600` Hold-Out Games)
Replacing every hold-out game's `metacritic_score` with `65` vs. `80` while holding all pre-launch attributes fixed:
- **Model 2 XGBoost:** **3.41×** mean revenue multiplier (median **3.50×**)
- **Model 2 Ridge:** **3.38×** constant multiplier (~**+8.5%** revenue per **+1** Metacritic point)

### Representative Wishlist-Tier Scenarios (Model 2 XGBoost)

| Wishlist Tier | Metacritic 65 (Median) | Metacritic 80 (Median) | 50% Interval (`P25–P75`, @80) | Median Uplift (`65 → 80`) | Expected Mean Δ (Smearing ×1.234)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **20k Indie** | $2.20M | $6.53M | $4.17M – $10.30M | **+$4.33M (2.97×)** | +$5.35M |
| **50k Mid-Tier (Hero Case)** | $3.96M | $15.56M | $9.94M – $24.55M | **+$11.60M (3.93×)** | +$14.32M |
| **150k AA** | $7.49M | $29.47M | $18.81M – $46.49M | **+$21.97M (3.93×)** | +$27.12M |

*\*Duan smearing-adjusted expected revenue: `exp(ŷ) × mean(exp(train_residuals))`. The uplift column represents the approximate break-even budget for a 6-month delay and polish cycle assuming quality moves from 65 to 80.*

![Delay vs Ship What-If Simulation](reports/what_if_delay_vs_ship.png)

---

## Repository Structure

```text
steam_dataset/
├── data/                            # Local / gitignored (place steam_game_hits.csv here)
├── notebooks/
│   └── eda.ipynb                    # Exploratory data analysis
├── reports/
│   ├── before-FE-fi.png
│   ├── model1_vs_model2_comparison.png
│   └── what_if_delay_vs_ship.png
├── src/
│   ├── data_prep.py                 # Train/test split, leakage assertions, log features
│   ├── optimization.py              # Optuna tuning CLI (KFold + early stopping + pruning)
│   ├── train.py                     # Model 1 & Model 2 benchmarks (XGBoost & Ridge)
│   └── what_if.py                   # Counterfactual simulation & report figure generation
├── requirements.txt
└── README.md
```

---

## How to Run

### Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run scripts as modules from the project root so imports resolve cleanly:

```powershell
# 1. Run full Model 1 & Model 2 benchmarks (5-fold CV + Hold-Out)
python -m src.train

# 2. Re-run Optuna hyperparameter tuning (--model 1 or 2)
python -m src.optimization --model 2 --n-trials 80

# 3. Run Delay-vs-Ship What-If simulations and regenerate report charts
python -m src.what_if
```
