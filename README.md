# NIFTY 500 Market Regime Detection

Identifies Bull, Bear and Sideways regimes in the NIFTY 500 index (2005–2026 daily data) using three independent methods — a rule-based classifier, a 50/200-day moving-average crossover, and a Gaussian Hidden Markov Model — and cross-checks them with several extended analyses: HMM model selection (AIC/BIC), stability across random seeds, out-of-sample validation, regime persistence, a regime-conditioned backtest vs. buy-and-hold, a Markov-Switching Regression, a Gaussian Mixture Model baseline, PELT change-point detection, and threshold/lookback-window robustness checks.

## Project structure

```
.
├── NIFTY_500-18-06-2005-to-18-06-2026.csv   # daily OHLC data, NSE
├── market_regime_base.py                     # original pipeline: cleaning, features,
│                                               #   rule-based / MA / 3-state HMM classification
├── market_regime_extended.py                  # extended analysis: model selection, stability,
│                                               #   backtest, alternative methods, robustness checks
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

## Usage

Run the base pipeline first (cleans the data, engineers features, produces the rule-based/MA/HMM classifications):

```bash
python market_regime_base.py
```

Then run the extended analysis (model selection, backtest, alternative methods, robustness checks):

```bash
python market_regime_extended.py
```

Both scripts read `NIFTY_500-18-06-2005-to-18-06-2026.csv` from the same folder they're run from, so they work out of the box after cloning — no need to edit any file paths, as long as the CSV stays alongside the scripts.

> Note: `market_regime_extended.py` is written as a set of independent functions (see the docstring at the top of the file); you can import and run individual sections rather than executing the whole script if you only need one piece of analysis.

## Data

`NIFTY_500-18-06-2005-to-18-06-2026.csv` — daily OHLC (Open/High/Low/Close), traded shares, and turnover for the NIFTY 500 index, 18 June 2005 to 18 June 2026, sourced from the National Stock Exchange of India (NSE).

## Methods summary

- **Rule-based classifier** — thresholds on 20-day return, price-to-50-day-MA ratio, and drawdown.
- **Moving-average filter** — 50-day vs. 200-day MA crossover.
- **Gaussian HMM** — unsupervised 3-state model on standardised return/volatility/drawdown/trend features, plus AIC/BIC model selection across 2–6 states, seed-stability checks, and train/test (2005–2020 / 2021–2026) validation.
- **Markov-Switching Regression** and **Gaussian Mixture Model** — alternative/independent cross-checks on the same regime structure.
- **PELT change-point detection** — model-free structural break detection on the raw price series.
- **Backtest** — a simple regime-conditioned long/cash strategy vs. buy-and-hold.

## Requirements

See `requirements.txt`. Tested with Python 3.10+.
