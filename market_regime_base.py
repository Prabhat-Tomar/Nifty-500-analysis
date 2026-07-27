import pandas as pd
import os

# Data file lives in the same folder as this script.
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "NIFTY_500-18-06-2005-to-18-06-2026.csv")

df = pd.read_csv(CSV_PATH)
df.head()
df.info()
df.describe()
df.isnull().sum()
print(df.isnull().sum())
print(df.columns)
print(df.columns.tolist())
df.columns = df.columns.str.strip()
print(df.columns.tolist())
df['Date'] = pd.to_datetime(df['Date'] ,dayfirst=True)
df= df.sort_values(by='Date')
df = df.reset_index(drop=True)
print(df.duplicated(subset=['Date']).sum())
df = df.drop_duplicates(subset=['Date'], keep='first')
print(df.duplicated(subset=['Date']).sum())
df['ret_1d'] = df['Close'].pct_change()
import numpy as np
df['log_ret_1d'] = np.log(df['Close'] / df['Close'].shift(1))
df['ret_20d'] = df['Close'].pct_change(20)
df['vol_20'] = df['ret_1d'].rolling(window=20).std()
print(df[['Date', 'Close', 'ret_1d', 'log_ret_1d', 'ret_20d', 'vol_20']].head(25))
df['ma_20'] = df['Close'].rolling(20).mean()
df['ma_50'] = df['Close'].rolling(50).mean()
df['ma_100'] = df['Close'].rolling(100).mean()
df['price_ma20_ratio'] = df['Close'] / df['ma_20']
df['price_ma50_ratio'] = df['Close'] / df['ma_50']
df['price_ma100_ratio'] = df['Close'] / df['ma_100']
print(df[['Date', 'Close', 'ma_20', 'ma_50', 'ma_100', 'price_ma20_ratio', 'price_ma50_ratio', 'price_ma100_ratio']].head(110))
df['running_max'] = df['Close'].cummax()
print(df[['Date','Close','ma_20','price_ma20_ratio']].tail())
df['running_max'] = df['Close'].cummax()
df['drawdown'] = (df['Close'] - df['running_max']) / df['running_max']
df['range_pct'] = (df['High'] - df['Low']) / df['Close']
print(df[['Date',
          'Close',
          'running_max',
          'drawdown',
          'range_pct']].tail(10))
print(df.columns.tolist())
feature_df = df.dropna().copy()

print(feature_df.shape)
print(feature_df.head())
df['running_max'] = df['Close'].cummax()
print(feature_df['ret_20d'].describe())

print(feature_df['drawdown'].describe())

print(feature_df['vol_20'].describe())

print(feature_df['price_ma50_ratio'].describe())
print("i am here")
import matplotlib.pyplot as plt
plt.figure(figsize=(8,5))
plt.hist(feature_df['ret_20d'], bins=50)
plt.title("Distribution of 20-Day Returns")
plt.xlabel("20-Day Return")
plt.ylabel("Frequency")
plt.show()
plt.figure(figsize=(8,5))
plt.hist(feature_df['drawdown'], bins=50)
plt.title("Distribution of Drawdown")
plt.xlabel("Drawdown")
plt.ylabel("Frequency")
plt.show()
plt.figure(figsize=(8,5))
plt.hist(feature_df['vol_20'], bins=50)
plt.title("Distribution of 20-Day Volatility")
plt.xlabel("Volatility")
plt.ylabel("Frequency")
plt.show()
plt.figure(figsize=(14,6))
plt.plot(feature_df['Date'], feature_df['Close'])

plt.title("NIFTY 500 Closing Price")
plt.xlabel("Date")
plt.ylabel("Close")

plt.show()
plt.figure(figsize=(14,6))
plt.plot(feature_df['Date'], feature_df['drawdown'])

plt.title("Drawdown Over Time")
plt.xlabel("Date")
plt.ylabel("Drawdown")

plt.show()
plt.figure(figsize=(14,6))
plt.plot(feature_df['Date'], feature_df['vol_20'])

plt.title("20-Day Rolling Volatility")
plt.xlabel("Date")
plt.ylabel("Volatility")

plt.show()
import seaborn as sns

corr = feature_df[['ret_20d',
                   'vol_20',
                   'drawdown',
                   'price_ma20_ratio',
                   'price_ma50_ratio',
                   'price_ma100_ratio']].corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm')

plt.title("Correlation Matrix")

plt.show()
plt.figure(figsize=(8,5))
plt.boxplot(feature_df['ret_20d'])

plt.title("Boxplot of 20-Day Returns")

plt.show()
plt.figure(figsize=(15,5))
plt.plot(feature_df['Date'], feature_df['Close'])

plt.title("NIFTY 500 Closing Price")
plt.xlabel("Year")
plt.ylabel("Index Level")
plt.show()
plt.figure(figsize=(15,5))
plt.plot(feature_df['Date'], feature_df['ret_20d'])

plt.title("20-Day Returns")
plt.xlabel("Year")
plt.ylabel("Return")
plt.show()
plt.figure(figsize=(15,5))
plt.plot(feature_df['Date'], feature_df['vol_20'])

plt.title("20-Day Rolling Volatility")
plt.xlabel("Year")
plt.ylabel("Volatility")
plt.show()
plt.figure(figsize=(8,5))
plt.boxplot(feature_df['ret_20d'])
plt.title("Boxplot of 20-Day Returns")
plt.show()
plt.figure(figsize=(8,5))
plt.boxplot(feature_df['vol_20'])
plt.title("Boxplot of Volatility")
plt.show()
print(feature_df[['ret_20d',
                  'drawdown',
                  'vol_20',
                  'price_ma50_ratio']].describe())
def classify_regime(row):

    # Bull Market
    if (row['ret_20d'] > 0.03) and \
       (row['price_ma50_ratio'] > 1.02) and \
       (row['drawdown'] > -0.08):

        return "Bull"

    # Bear Market
    elif (row['ret_20d'] < -0.03) and \
         (row['drawdown'] < -0.10):

        return "Bear"

    # Sideways Market
    else:

        return "Sideways"
print("Function created successfully")

feature_df['Rule_Regime'] = feature_df.apply(classify_regime, axis=1)

print("Rule_Regime column created")

print(feature_df['Rule_Regime'].value_counts())
import matplotlib.pyplot as plt

feature_df['Rule_Regime'].value_counts().plot(
    kind='bar',
    figsize=(7,5)
)

plt.title("Distribution of Rule-Based Market Regimes")
plt.xlabel("Market Regime")
plt.ylabel("Number of Trading Days")

plt.show()
plt.figure(figsize=(15,6))

bull = feature_df[feature_df['Rule_Regime']=="Bull"]
bear = feature_df[feature_df['Rule_Regime']=="Bear"]
side = feature_df[feature_df['Rule_Regime']=="Sideways"]

plt.scatter(bull['Date'], bull['Close'],
            label="Bull", s=8)

plt.scatter(bear['Date'], bear['Close'],
            label="Bear", s=8)

plt.scatter(side['Date'], side['Close'],
            label="Sideways", s=8)

plt.legend()
plt.title("Rule-Based Market Regimes")
plt.xlabel("Date")
plt.ylabel("NIFTY 500")

plt.show()
regime_summary = feature_df.groupby("Rule_Regime")[[
    "ret_20d",
    "vol_20",
    "drawdown"
]].mean()

print(regime_summary)
feature_df.groupby("Rule_Regime").size()
feature_df["Previous_Regime"] = feature_df["Rule_Regime"].shift(1)

transition = pd.crosstab(
    feature_df["Previous_Regime"],
    feature_df["Rule_Regime"]
)

print(transition)
feature_df.to_csv("rule_based_market_regime.csv", index=False)
median_summary = feature_df.groupby("Rule_Regime")[[
    "ret_20d",
    "vol_20",
    "drawdown"
]].median()

print(median_summary)
feature_df.groupby("Rule_Regime")[[
    "price_ma20_ratio",
    "price_ma50_ratio",
    "price_ma100_ratio"
]].mean()
ma_summary = feature_df.groupby("Rule_Regime")[[
    "price_ma20_ratio",
    "price_ma50_ratio",
    "price_ma100_ratio"
]].mean()

print(ma_summary)
hmm_features = feature_df[[
    'ret_20d',
    'vol_20',
    'drawdown',
    'price_ma50_ratio'
]].copy()
print(hmm_features.head())

print(hmm_features.shape)

print(hmm_features.describe())
# 50-day moving average
df["MA50"] = df["Close"].rolling(window=50).mean()

# 200-day moving average
df["MA200"] = df["Close"].rolling(window=200).mean()
df["MA_Regime"] = "Sideways"
bull = (
    (df["Close"] > df["MA50"]) &
    (df["MA50"] > df["MA200"])
)

df.loc[bull, "MA_Regime"] = "Bull"
bear = (
    (df["Close"] < df["MA50"]) &
    (df["MA50"] < df["MA200"])
)

df.loc[bear, "MA_Regime"] = "Bear"
print(df["MA_Regime"].value_counts())
import matplotlib.pyplot as plt

plt.figure(figsize=(16,7))

plt.plot(df.index, df["Close"], color="black", linewidth=1.5, label="Close")

colors = {
    "Bull": "green",
    "Bear": "red",
    "Sideways": "orange"
}

for regime in colors:
    mask = df["MA_Regime"] == regime
    plt.scatter(
        df.index[mask],
        df.loc[mask, "Close"],
        s=8,
        color=colors[regime],
        label=regime
    )

plt.title("Market Regimes using 50/200 Moving Average Filter")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(True)

print(df.columns.tolist())
feature_df["MA_Regime"] = df.loc[feature_df.index, "MA_Regime"]
comparison = pd.crosstab(
    feature_df["Rule_Regime"],
    feature_df["MA_Regime"],
    margins=True
)

print(comparison)
agreement = (
    feature_df["Rule_Regime"] ==
    feature_df["MA_Regime"]
).mean() * 100

print(f"Agreement between methods: {agreement:.2f}%")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(12,5))

feature_df["Rule_Regime"].value_counts().plot(
    kind="bar",
    ax=ax[0],
    title="Rule-Based"
)

feature_df["MA_Regime"].value_counts().plot(
    kind="bar",
    ax=ax[1],
    title="Moving Average"
)

plt.tight_layout()
plt.show()
comparison = pd.crosstab(
    feature_df["Rule_Regime"],
    feature_df["MA_Regime"]
)

print(comparison)
from sklearn.preprocessing import StandardScaler

print("Imported successfully!")
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM

# Scale features
scaler = StandardScaler()
hmm_features_scaled = scaler.fit_transform(hmm_features)

# Train HMM
hmm = GaussianHMM(
    n_components=3,
    covariance_type="full",
    n_iter=1000,
    random_state=42
)

hmm.fit(hmm_features_scaled)

# Predict states
feature_df["HMM_State"] = hmm.predict(hmm_features_scaled)

print(feature_df["HMM_State"].value_counts())
state_summary = feature_df.groupby("HMM_State")[[
    "ret_20d",
    "vol_20",
    "drawdown",
    "price_ma50_ratio"
]].mean()

print(state_summary)
state_count = feature_df.groupby("HMM_State").size()

print(state_count)
import matplotlib.pyplot as plt

plt.figure(figsize=(16,7))

plt.plot(
    feature_df["Date"],
    feature_df["Close"],
    color="black",
    linewidth=1,
    alpha=0.5,
    label="Close"
)

colors = {
    0: "red",
    1: "orange",
    2: "green"
}

for state in sorted(feature_df["HMM_State"].unique()):
    mask = feature_df["HMM_State"] == state

    plt.scatter(
        feature_df.loc[mask, "Date"],
        feature_df.loc[mask, "Close"],
        s=8,
        color=colors[state],
        label=f"State {state}"
    )

plt.title("Hidden Markov Model Market Regimes")
plt.xlabel("Date")
plt.ylabel("NIFTY 500")
plt.legend()
plt.grid(True)

plt.show()
state_summary = feature_df.groupby("HMM_State")[[
    "ret_20d",
    "vol_20",
    "drawdown",
    "price_ma50_ratio"
]].mean()

print(state_summary)
mapping = {
    0: "Bear",
    1: "Sideways",
    2: "Bull"
}

feature_df["HMM_Regime"] = feature_df["HMM_State"].map(mapping)
print(feature_df["HMM_Regime"].value_counts())
hmm_summary = feature_df.groupby("HMM_Regime")[[
    "ret_20d",
    "vol_20",
    "drawdown",
    "price_ma50_ratio"
]].mean()

print(hmm_summary)
feature_df["Previous_HMM"] = feature_df["HMM_Regime"].shift(1)

transition_hmm = pd.crosstab(
    feature_df["Previous_HMM"],
    feature_df["HMM_Regime"]
)

print(transition_hmm)
comparison_rule_hmm = pd.crosstab(
    feature_df["Rule_Regime"],
    feature_df["HMM_Regime"],
    margins=True
)

print(comparison_rule_hmm)
comparison_ma_hmm = pd.crosstab(
    feature_df["MA_Regime"],
    feature_df["HMM_Regime"],
    margins=True
)

print(comparison_ma_hmm)
rule_hmm = (
    feature_df["Rule_Regime"] ==
    feature_df["HMM_Regime"]
).mean() * 100

ma_hmm = (
    feature_df["MA_Regime"] ==
    feature_df["HMM_Regime"]
).mean() * 100

print(f"Rule vs HMM Agreement: {rule_hmm:.2f}%")
print(f"MA vs HMM Agreement: {ma_hmm:.2f}%")