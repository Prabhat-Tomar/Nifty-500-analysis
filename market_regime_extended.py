"""
NIFTY 500 Market Regime Analysis — Extensions
===============================================

Builds on the original rule-based / moving-average / HMM regime pipeline.
Adds:
  1. HMM model selection (AIC/BIC across n_components)
  2. HMM state stability check across random seeds
  3. Train/test split validation of the HMM
  4. Regime persistence / duration analysis
  5. Extra features: volume/turnover, rolling skew & kurtosis
  6. Regime-conditioned strategy backtest vs. buy-and-hold
  7. Alternative regime-detection methods: Markov-Switching regression,
     Gaussian Mixture Model (non-sequential baseline), change-point detection
  8. Robustness / sensitivity checks on rule-based thresholds and lookback window

Run sections independently — each is wrapped in a function so you can comment
out the ones you don't need. Requires: pandas, numpy, matplotlib, seaborn,
scikit-learn, hmmlearn, statsmodels, ruptures.

    pip install pandas numpy matplotlib seaborn scikit-learn hmmlearn statsmodels ruptures
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIG — data file lives in the same folder as this script, so this runs
# on any machine right after cloning the repo, no path editing needed.
# ---------------------------------------------------------------------------
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "NIFTY_500-18-06-2005-to-18-06-2026.csv")


# ---------------------------------------------------------------------------
# 0. LOAD + BASE FEATURE ENGINEERING  (same as the original script)
# ---------------------------------------------------------------------------
def load_and_engineer(csv_path=CSV_PATH):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    df = df.sort_values(by='Date').reset_index(drop=True)
    df = df.drop_duplicates(subset=['Date'], keep='first')

    df['ret_1d'] = df['Close'].pct_change()
    df['log_ret_1d'] = np.log(df['Close'] / df['Close'].shift(1))
    df['ret_20d'] = df['Close'].pct_change(20)
    df['vol_20'] = df['ret_1d'].rolling(window=20).std()

    df['ma_20'] = df['Close'].rolling(20).mean()
    df['ma_50'] = df['Close'].rolling(50).mean()
    df['ma_100'] = df['Close'].rolling(100).mean()
    df['price_ma20_ratio'] = df['Close'] / df['ma_20']
    df['price_ma50_ratio'] = df['Close'] / df['ma_50']
    df['price_ma100_ratio'] = df['Close'] / df['ma_100']

    df['running_max'] = df['Close'].cummax()
    df['drawdown'] = (df['Close'] - df['running_max']) / df['running_max']
    df['range_pct'] = (df['High'] - df['Low']) / df['Close']

    return df


def add_rule_regime(feature_df):
    def classify_regime(row):
        if (row['ret_20d'] > 0.03) and (row['price_ma50_ratio'] > 1.02) and (row['drawdown'] > -0.08):
            return "Bull"
        elif (row['ret_20d'] < -0.03) and (row['drawdown'] < -0.10):
            return "Bear"
        else:
            return "Sideways"
    feature_df = feature_df.copy()
    feature_df['Rule_Regime'] = feature_df.apply(classify_regime, axis=1)
    return feature_df


# ===========================================================================
# 1. HMM MODEL SELECTION — AIC / BIC across number of hidden states
# ===========================================================================
def hmm_model_selection(feature_df, feature_cols=None, max_states=6, n_iter=1000, random_state=42):
    """
    Fits Gaussian HMMs with n_components = 2..max_states and reports
    log-likelihood, AIC, and BIC for each, so the state count isn't just
    assumed — it's chosen by evidence.
    """
    from sklearn.preprocessing import StandardScaler
    from hmmlearn.hmm import GaussianHMM

    feature_cols = feature_cols or ['ret_20d', 'vol_20', 'drawdown', 'price_ma50_ratio']
    X = feature_df[feature_cols].dropna().copy()
    X_scaled = StandardScaler().fit_transform(X)

    n_obs, n_features = X_scaled.shape
    results = []

    for k in range(2, max_states + 1):
        model = GaussianHMM(n_components=k, covariance_type="full",
                             n_iter=n_iter, random_state=random_state)
        model.fit(X_scaled)
        log_likelihood = model.score(X_scaled)

        # Parameter count for a full-covariance Gaussian HMM:
        # transition matrix: k*(k-1)
        # initial state probs: k-1
        # means: k*n_features
        # covariances (full, symmetric): k * n_features*(n_features+1)/2
        n_params = (k * (k - 1)) + (k - 1) + (k * n_features) + \
                   (k * n_features * (n_features + 1) // 2)

        aic = -2 * log_likelihood + 2 * n_params
        bic = -2 * log_likelihood + n_params * np.log(n_obs)

        results.append({
            "n_states": k,
            "log_likelihood": log_likelihood,
            "n_params": n_params,
            "AIC": aic,
            "BIC": bic
        })
        print(f"n_states={k}:  logL={log_likelihood:.1f}   AIC={aic:.1f}   BIC={bic:.1f}")

    results_df = pd.DataFrame(results)

    plt.figure(figsize=(8, 5))
    plt.plot(results_df['n_states'], results_df['AIC'], marker='o', label='AIC')
    plt.plot(results_df['n_states'], results_df['BIC'], marker='s', label='BIC')
    plt.xlabel("Number of Hidden States")
    plt.ylabel("Information Criterion (lower = better)")
    plt.title("HMM Model Selection: AIC / BIC vs. Number of States")
    plt.legend()
    plt.tight_layout()
    plt.savefig("hmm_model_selection.png", dpi=130)
    plt.show()

    best_aic = results_df.loc[results_df['AIC'].idxmin(), 'n_states']
    best_bic = results_df.loc[results_df['BIC'].idxmin(), 'n_states']
    print(f"\nBest n_states by AIC: {best_aic}")
    print(f"Best n_states by BIC: {best_bic}")

    return results_df


# ===========================================================================
# 2. HMM STABILITY CHECK — does the same regime structure emerge across seeds?
# ===========================================================================
def hmm_stability_check(feature_df, feature_cols=None, n_states=3, seeds=range(10), n_iter=1000):
    """
    Refits the HMM with several random seeds and reports how often each
    day's predicted state agrees with the state predicted under seed=42
    (after best-matching states across runs via mean 20d return ranking).
    """
    from sklearn.preprocessing import StandardScaler
    from hmmlearn.hmm import GaussianHMM

    feature_cols = feature_cols or ['ret_20d', 'vol_20', 'drawdown', 'price_ma50_ratio']
    X = feature_df[feature_cols].dropna().copy()
    idx = X.index
    X_scaled = StandardScaler().fit_transform(X)

    reference_labels = None
    agreement_scores = []
    all_predictions = {}

    for seed in seeds:
        model = GaussianHMM(n_components=n_states, covariance_type="full",
                             n_iter=n_iter, random_state=seed)
        model.fit(X_scaled)
        states = model.predict(X_scaled)

        # order states by mean ret_20d so labels are comparable across seeds
        tmp = pd.DataFrame({"state": states, "ret_20d": X['ret_20d'].values})
        order = tmp.groupby("state")["ret_20d"].mean().sort_values().index.tolist()
        remap = {old: new for new, old in enumerate(order)}  # 0=worst return ... k-1=best
        relabeled = pd.Series(states).map(remap).values

        all_predictions[seed] = relabeled

        if reference_labels is None:
            reference_labels = relabeled
        else:
            agreement = (relabeled == reference_labels).mean() * 100
            agreement_scores.append(agreement)
            print(f"Seed {seed} vs. seed {list(seeds)[0]}: {agreement:.2f}% state agreement")

    if agreement_scores:
        print(f"\nMean agreement across seeds (vs. first seed): {np.mean(agreement_scores):.2f}%")
        print(f"Min agreement: {np.min(agreement_scores):.2f}%   Max agreement: {np.max(agreement_scores):.2f}%")

    pred_df = pd.DataFrame(all_predictions, index=idx)
    return pred_df


# ===========================================================================
# 3. TRAIN / TEST SPLIT — does the HMM generalize out-of-sample?
# ===========================================================================
def hmm_train_test_validation(feature_df, feature_cols=None, split_date="2021-01-01",
                               n_states=3, n_iter=1000, random_state=42):
    """
    Fits the HMM on data before split_date, then uses the *fitted* model
    (not refit) to predict states on data after split_date via .predict()
    and .score(), so we can see whether the learned regime structure holds up.
    """
    from sklearn.preprocessing import StandardScaler
    from hmmlearn.hmm import GaussianHMM

    feature_cols = feature_cols or ['ret_20d', 'vol_20', 'drawdown', 'price_ma50_ratio']
    fdf = feature_df.dropna(subset=feature_cols + ['Date']).copy()

    train = fdf[fdf['Date'] < split_date]
    test = fdf[fdf['Date'] >= split_date]

    scaler = StandardScaler().fit(train[feature_cols])
    X_train = scaler.transform(train[feature_cols])
    X_test = scaler.transform(test[feature_cols])

    model = GaussianHMM(n_components=n_states, covariance_type="full",
                         n_iter=n_iter, random_state=random_state)
    model.fit(X_train)

    train_ll_per_obs = model.score(X_train) / len(X_train)
    test_ll_per_obs = model.score(X_test) / len(X_test)

    print(f"Train period: {train['Date'].min().date()} to {train['Date'].max().date()}  ({len(train)} days)")
    print(f"Test period:  {test['Date'].min().date()} to {test['Date'].max().date()}  ({len(test)} days)")
    print(f"Train avg log-likelihood/obs: {train_ll_per_obs:.4f}")
    print(f"Test avg log-likelihood/obs:  {test_ll_per_obs:.4f}")
    print("(test << train would suggest the regime structure doesn't generalize; "
          "similar magnitudes suggest it holds up out-of-sample)")

    test = test.copy()
    test['HMM_State'] = model.predict(X_test)
    return model, train, test


# ===========================================================================
# 4. REGIME PERSISTENCE / DURATION ANALYSIS
# ===========================================================================
def regime_duration_analysis(feature_df, regime_col="Rule_Regime", label=""):
    """
    Computes (a) expected regime duration from the transition matrix
    (1 / (1 - p_ii)) and (b) actual historical spell lengths, and plots
    a duration histogram per regime.
    """
    regimes = feature_df[regime_col].dropna().reset_index(drop=True)

    # --- transition-matrix-implied expected duration ---
    prev = regimes.shift(1)
    trans = pd.crosstab(prev, regimes)
    trans_prob = trans.div(trans.sum(axis=1), axis=0)

    expected_duration = {}
    for r in trans_prob.index:
        p_stay = trans_prob.loc[r, r] if r in trans_prob.columns else 0
        expected_duration[r] = 1 / (1 - p_stay) if p_stay < 1 else np.inf

    print(f"\n--- {label} Expected Regime Duration (from transition matrix) ---")
    for r, d in expected_duration.items():
        print(f"  {r}: {d:.1f} days")

    # --- actual historical spell lengths ---
    spell_id = (regimes != regimes.shift(1)).cumsum()
    spells = regimes.groupby(spell_id).agg(['first', 'count'])
    spells.columns = ['regime', 'length']

    print(f"\n--- {label} Actual Historical Spell Lengths ---")
    print(spells.groupby('regime')['length'].describe())

    fig, axes = plt.subplots(1, len(spells['regime'].unique()), figsize=(14, 4))
    for ax, r in zip(np.atleast_1d(axes), sorted(spells['regime'].unique())):
        sub = spells[spells['regime'] == r]['length']
        ax.hist(sub, bins=20, color='steelblue', edgecolor='white')
        ax.set_title(f"{r} Spell Length")
        ax.set_xlabel("Days"); ax.set_ylabel("Frequency")
    plt.suptitle(f"{label} Regime Spell-Length Distribution")
    plt.tight_layout()
    plt.savefig(f"{label.lower().replace(' ', '_')}_spell_lengths.png", dpi=130)
    plt.show()

    return expected_duration, spells


# ===========================================================================
# 5. EXTRA FEATURES — volume/turnover, rolling skew & kurtosis
# ===========================================================================
def add_extra_features(df):
    df = df.copy()

    # Volume / turnover based features (raw columns already in the CSV)
    if 'Shares Traded' in df.columns:
        df['volume_ma20'] = df['Shares Traded'].rolling(20).mean()
        df['volume_ratio'] = df['Shares Traded'] / df['volume_ma20']
    if 'Turnover (₹ Cr)' in df.columns:
        df['turnover_ma20'] = df['Turnover (₹ Cr)'].rolling(20).mean()
        df['turnover_ratio'] = df['Turnover (₹ Cr)'] / df['turnover_ma20']

    # Rolling skewness & kurtosis of daily returns (crash-risk signals)
    df['skew_20'] = df['ret_1d'].rolling(20).skew()
    df['kurt_20'] = df['ret_1d'].rolling(20).kurt()

    return df


# ===========================================================================
# 6. REGIME-CONDITIONED STRATEGY BACKTEST vs. BUY-AND-HOLD
# ===========================================================================
def regime_backtest(feature_df, regime_col="Rule_Regime",
                     invested_regimes=("Bull", "Sideways"), label=""):
    """
    Simple long/cash strategy: stay invested (earn next day's return) when
    in `invested_regimes`, otherwise sit in cash (0% return). Signal is
    lagged by one day to avoid look-ahead bias (today's regime label uses
    today's close, so we can only act on it starting tomorrow).
    """
    bt = feature_df[['Date', 'ret_1d', regime_col]].dropna().copy()
    bt['signal'] = bt[regime_col].isin(invested_regimes).astype(int)
    bt['signal_lagged'] = bt['signal'].shift(1).fillna(0)

    bt['strategy_ret'] = bt['ret_1d'] * bt['signal_lagged']
    bt['bh_ret'] = bt['ret_1d']

    bt['strategy_cum'] = (1 + bt['strategy_ret']).cumprod()
    bt['bh_cum'] = (1 + bt['bh_ret']).cumprod()

    def annualize_return(cum_series, periods_per_year=252):
        n = len(cum_series)
        total_return = cum_series.iloc[-1]
        return total_return ** (periods_per_year / n) - 1

    def annualize_vol(ret_series, periods_per_year=252):
        return ret_series.std() * np.sqrt(periods_per_year)

    def max_drawdown(cum_series):
        running_max = cum_series.cummax()
        dd = (cum_series - running_max) / running_max
        return dd.min()

    strat_cagr = annualize_return(bt['strategy_cum'])
    bh_cagr = annualize_return(bt['bh_cum'])
    strat_vol = annualize_vol(bt['strategy_ret'])
    bh_vol = annualize_vol(bt['bh_ret'])
    strat_sharpe = strat_cagr / strat_vol if strat_vol > 0 else np.nan
    bh_sharpe = bh_cagr / bh_vol if bh_vol > 0 else np.nan
    strat_mdd = max_drawdown(bt['strategy_cum'])
    bh_mdd = max_drawdown(bt['bh_cum'])

    print(f"\n--- {label} Regime-Conditioned Backtest ---")
    print(f"Invested when regime in: {invested_regimes}")
    print(f"{'Metric':<20}{'Strategy':>15}{'Buy & Hold':>15}")
    print(f"{'CAGR':<20}{strat_cagr*100:>14.2f}%{bh_cagr*100:>14.2f}%")
    print(f"{'Annualized Vol':<20}{strat_vol*100:>14.2f}%{bh_vol*100:>14.2f}%")
    print(f"{'Sharpe (rf=0)':<20}{strat_sharpe:>15.2f}{bh_sharpe:>15.2f}")
    print(f"{'Max Drawdown':<20}{strat_mdd*100:>14.2f}%{bh_mdd*100:>14.2f}%")
    print(f"{'Time invested':<20}{bt['signal_lagged'].mean()*100:>14.2f}%")

    plt.figure(figsize=(14, 6))
    plt.plot(bt['Date'], bt['strategy_cum'], label=f"Regime Strategy ({label})", color='seagreen')
    plt.plot(bt['Date'], bt['bh_cum'], label="Buy & Hold", color='black', alpha=0.6)
    plt.yscale('log')
    plt.title(f"Regime-Conditioned Strategy vs. Buy & Hold ({label})")
    plt.xlabel("Date"); plt.ylabel("Cumulative Growth (log scale)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"backtest_{label.lower().replace(' ', '_')}.png", dpi=130)
    plt.show()

    return bt, {
        "strategy_cagr": strat_cagr, "bh_cagr": bh_cagr,
        "strategy_vol": strat_vol, "bh_vol": bh_vol,
        "strategy_sharpe": strat_sharpe, "bh_sharpe": bh_sharpe,
        "strategy_mdd": strat_mdd, "bh_mdd": bh_mdd,
    }


# ===========================================================================
# 7a. ALTERNATIVE METHOD — Markov-Switching Regression (statsmodels)
# ===========================================================================
def markov_switching_regression(feature_df, k_regimes=3):
    """
    Fits a Markov-switching model directly on daily returns (mean and
    variance switch by regime). More interpretable than HMM since you get
    a regression-style mean/variance per regime plus transition probabilities.
    """
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    ret = feature_df['ret_1d'].dropna() * 100  # percent for numerical stability
    model = MarkovRegression(ret, k_regimes=k_regimes, trend='c', switching_variance=True)
    res = model.fit()

    print(res.summary())

    fig, axes = plt.subplots(k_regimes, 1, figsize=(12, 2.5 * k_regimes), sharex=True)
    for i, ax in enumerate(np.atleast_1d(axes)):
        ax.plot(res.smoothed_marginal_probabilities[i])
        ax.set_ylabel(f"P(Regime {i})")
    plt.xlabel("Observation")
    plt.suptitle("Markov-Switching Regression: Smoothed Regime Probabilities")
    plt.tight_layout()
    plt.savefig("markov_switching_probs.png", dpi=130)
    plt.show()

    return res


# ===========================================================================
# 7b. ALTERNATIVE METHOD — Gaussian Mixture Model (non-sequential baseline)
# ===========================================================================
def gmm_baseline(feature_df, feature_cols=None, n_components=3, random_state=42):
    """
    Clusters the same features with a GMM (no sequential/Markov structure)
    as a baseline to contrast against the HMM. If GMM and HMM regimes look
    very similar, the "hidden Markov" transition structure isn't adding much;
    if they diverge, the sequential modeling is doing real work.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.mixture import GaussianMixture

    feature_cols = feature_cols or ['ret_20d', 'vol_20', 'drawdown', 'price_ma50_ratio']
    X = feature_df[feature_cols].dropna().copy()
    X_scaled = StandardScaler().fit_transform(X)

    gmm = GaussianMixture(n_components=n_components, covariance_type='full',
                           random_state=random_state)
    labels = gmm.fit_predict(X_scaled)

    result = X.copy()
    result['GMM_State'] = labels

    print("GMM cluster sizes:")
    print(result['GMM_State'].value_counts())
    print("\nGMM cluster feature means:")
    print(result.groupby('GMM_State')[feature_cols].mean())

    return result, gmm


# ===========================================================================
# 7c. ALTERNATIVE METHOD — Change-Point Detection (ruptures)
# ===========================================================================
def changepoint_detection(feature_df, signal_col='Close', model='rbf', penalty=10):
    """
    Detects structural breaks in the price series directly, independent of
    any regime-labeling scheme. Useful as a purely statistical cross-check
    on whether the Bull/Bear boundaries from the other methods line up with
    detected change points.
    """
    import ruptures as rpt

    signal = feature_df[signal_col].dropna().values
    algo = rpt.Pelt(model=model).fit(signal)
    change_points = algo.predict(pen=penalty)

    dates = feature_df['Date'].dropna().reset_index(drop=True)

    plt.figure(figsize=(14, 6))
    plt.plot(dates, signal, color='black', linewidth=1)
    for cp in change_points[:-1]:  # last point is just len(signal)
        plt.axvline(dates.iloc[cp - 1], color='red', alpha=0.6, linestyle='--')
    plt.title(f"Change-Point Detection on {signal_col} (PELT, penalty={penalty})")
    plt.xlabel("Date"); plt.ylabel(signal_col)
    plt.tight_layout()
    plt.savefig("changepoint_detection.png", dpi=130)
    plt.show()

    print(f"Detected {len(change_points) - 1} change points.")
    change_dates = [dates.iloc[cp - 1] for cp in change_points[:-1]]
    return change_dates


# ===========================================================================
# 8. ROBUSTNESS / SENSITIVITY CHECKS
# ===========================================================================
def rule_threshold_sensitivity(feature_df, ret_thresholds=(0.02, 0.03, 0.04),
                                ma_thresholds=(1.01, 1.02, 1.03),
                                dd_thresholds=(-0.06, -0.08, -0.10)):
    """
    Re-runs the rule-based classifier across a small grid of threshold
    choices and reports how much the resulting regime day-counts move,
    so a single "eyeballed" threshold isn't silently driving the results.
    """
    rows = []
    for rt in ret_thresholds:
        for mt in ma_thresholds:
            for dt in dd_thresholds:
                def classify(row, rt=rt, mt=mt, dt=dt):
                    if (row['ret_20d'] > rt) and (row['price_ma50_ratio'] > mt) and (row['drawdown'] > dt):
                        return "Bull"
                    elif (row['ret_20d'] < -rt) and (row['drawdown'] < dt * 1.25):
                        return "Bear"
                    else:
                        return "Sideways"
                labels = feature_df.apply(classify, axis=1)
                counts = labels.value_counts()
                rows.append({
                    "ret_threshold": rt, "ma_threshold": mt, "dd_threshold": dt,
                    "Bull_pct": counts.get("Bull", 0) / len(labels) * 100,
                    "Bear_pct": counts.get("Bear", 0) / len(labels) * 100,
                    "Sideways_pct": counts.get("Sideways", 0) / len(labels) * 100,
                })
    sens_df = pd.DataFrame(rows)
    print(sens_df.describe()[['Bull_pct', 'Bear_pct', 'Sideways_pct']])
    print("\nFull grid:")
    print(sens_df)
    return sens_df


def lookback_window_sensitivity(df, windows=(10, 20, 40)):
    """
    Recomputes ret_Nd / vol_N for alternative lookback windows and reports
    correlation with the original 20-day versions, to check regimes aren't
    an artifact of one specific window choice.
    """
    base_ret = df['Close'].pct_change(20)
    base_vol = df['ret_1d'].rolling(20).std()

    results = {}
    for w in windows:
        ret_w = df['Close'].pct_change(w)
        vol_w = df['ret_1d'].rolling(w).std()
        results[w] = {
            "ret_corr_with_20d": ret_w.corr(base_ret),
            "vol_corr_with_20d": vol_w.corr(base_vol),
        }

    result_df = pd.DataFrame(results).T
    print(result_df)
    return result_df


# ===========================================================================
# MAIN — run everything end-to-end
# ===========================================================================
if __name__ == "__main__":
    print("Loading data and engineering base features...")
    df = load_and_engineer()
    df = add_extra_features(df)
    feature_df = df.dropna(subset=['ret_20d', 'vol_20', 'drawdown', 'price_ma50_ratio']).copy()
    feature_df = add_rule_regime(feature_df)

    print("\n================ 1. HMM MODEL SELECTION ================")
    model_selection_results = hmm_model_selection(feature_df, max_states=6)

    print("\n================ 2. HMM STABILITY CHECK ================")
    stability_results = hmm_stability_check(feature_df, n_states=3, seeds=range(5))

    print("\n================ 3. TRAIN/TEST VALIDATION ================")
    hmm_model, train_set, test_set = hmm_train_test_validation(feature_df, split_date="2021-01-01")

    print("\n================ 4. REGIME DURATION ANALYSIS ================")
    expected_dur, spells = regime_duration_analysis(feature_df, regime_col="Rule_Regime", label="Rule-Based")

    print("\n================ 6. REGIME-CONDITIONED BACKTEST ================")
    bt, metrics = regime_backtest(feature_df, regime_col="Rule_Regime",
                                   invested_regimes=("Bull", "Sideways"), label="Rule-Based")

    print("\n================ 7a. MARKOV-SWITCHING REGRESSION ================")
    ms_res = markov_switching_regression(feature_df, k_regimes=3)

    print("\n================ 7b. GMM BASELINE ================")
    gmm_result, gmm_model = gmm_baseline(feature_df, n_components=3)

    print("\n================ 7c. CHANGE-POINT DETECTION ================")
    change_dates = changepoint_detection(feature_df, signal_col='Close', penalty=15)

    print("\n================ 8. ROBUSTNESS CHECKS ================")
    sens_df = rule_threshold_sensitivity(feature_df)
    lookback_df = lookback_window_sensitivity(df)

    print("\nAll extensions complete.")