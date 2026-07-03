# Financial Market Predictive Analytics

The notebooks ask whether ten years of NVIDIA's daily price history can forecast the stock's return over the next day or the next week well enough to act on, and whether any trading rule built on that history beats buying and holding the stock once costs are paid. Every forecast is made in a walk forward test that uses only data known on the evening it is made, and every model and rule is compared with a random walk, a constant drift and buy and hold, with intervals. The models run from ARIMA and Prophet through gradient boosting, an LSTM and reinforcement learning agents to pretrained forecasters run zero shot. A last notebook freezes every model as it stood in January 2025 and scores it on the year that followed.

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)

*Educational project. Nothing here is trading or investment advice, and no result in it is a recommendation to buy, sell or hold any security.*

## The question

Can daily price history forecast NVDA's next day or next week well enough to act on, and does any trading rule built on it beat buy and hold after costs? The project answers in steps, and each notebook picks up the question the one before it left open. What does the series look like, and what makes it hard to forecast? How should a forecast be tested so that a good score means something, and which simple baseline sets the bar? Do ARIMA, exponential smoothing or Prophet find anything in past returns that a constant drift misses? Do gradient boosting on lagged features or a small LSTM find it instead? Do reinforcement learning agents, alone or voting together, beat buy and hold over a test period kept out of training? How much of any edge survives realistic costs, a fill at the next open and a change of regime? What did the models and rules say on the evening before the days that shaped these years? Do forecasters pretrained on many other series, run zero shot, see anything in NVDA that its own history did not show? Does a model pretrained on tables of features, TabPFN, find what the trees missed in the same lagged features? Does a pretrained forecaster that reads the market alongside the stock see anything that the stock alone does not show? And does any of it hold up on the year after January 2025, which none of the choices in the project could have seen?

## The data

`data/nvda_spy_daily_returns.csv` holds 2,531 trading days from 5 January 2015 to 27 January 2025, for NVDA and for the SPDR S&P 500 ETF (SPY). Each row has NVDA's close to close log return from adjusted prices, its overnight gap, its high to low range and the change in its volume, and SPY's log return. The file holds derived ratios only. The prices come from Yahoo Finance, whose terms allow personal use only, so the raw prices are not committed. [DATA_SOURCES.md](DATA_SOURCES.md) gives the one line that fetches the prices, the code that turns the prices into the committed file, its checksum and the limits of the data. Every price chart in the notebooks is rebuilt by compounding the returns. `data/nvda_spy_daily_returns_2025.csv` adds the 254 trading days from 28 January 2025 to 30 January 2026, built the same way, for the forward test.

## Results

The forecasts start on 2 January 2019 and run to 17 January 2025, 1,521 origins for both horizons, with models refitted on an expanding window. R2 is the out of sample R2 against the random walk, so a positive value beats it, and the p value comes from a Diebold-Mariano test against the random walk with a Newey-West variance over 10 lags.

| Forecast | R2, next day | p, next day | R2, next week | p, next week | Notebook |
|---|---|---|---|---|---|
| Drift, the mean return so far | 0.0050 | 0.1043 | 0.0280 | 0.0753 | Baselines |
| Seasonal naive | -0.9437 | below 0.0001 | -0.9006 | below 0.0001 | Baselines |
| ARIMA(0, 0, 0), chosen by AIC | 0.0050 | 0.1020 | 0.0279 | 0.0777 | Classical models |
| ARIMA(2, 0, 2) | -0.0034 | 0.5821 | 0.0252 | 0.1116 | Classical models |
| Damped trend ETS | 0.0038 | 0.3604 | 0.0073 | 0.4217 | Classical models |
| Prophet, change in its line | -0.0114 | 0.1251 | -0.0498 | 0.0818 | Classical models |
| Ridge regression on 16 features | 0.0001 | 0.9828 | 0.0233 | 0.1498 | Gradient boosting and LSTM |
| Gradient boosting on 16 features | -0.0150 | 0.1341 | -0.0357 | 0.1649 | Gradient boosting and LSTM |
| LSTM, three seeds averaged | 0.0026 | 0.7300 | 0.0104 | 0.5721 | Gradient boosting and LSTM |
| Gradient boosting with early stopping on the latest year | -0.0020 | 0.7047 | 0.0091 | 0.6505 | Zero shot foundation models |
| Chronos-Bolt small, zero shot on returns | -0.0068 | 0.1945 | -0.0036 | 0.8564 | Zero shot foundation models |
| Chronos-Bolt base, zero shot on returns | -0.0057 | 0.3117 | -0.0088 | 0.6828 | Zero shot foundation models |
| Chronos-Bolt small, zero shot on prices | -0.1348 | below 0.0001 | -0.0333 | 0.2243 | Zero shot foundation models |
| TabPFN v2 on the last 1,000 rows | 0.0069 | 0.2899 | -0.3240 | below 0.0001 | TabPFN on lagged features |
| Gradient boosting on the same 1,000 rows | -0.0320 | 0.0115 | -0.0553 | 0.0375 | TabPFN on lagged features |
| Drift, every fifth origin | 0.0046 | 0.551 | 0.0251 | 0.127 | Chronos-2 and TiRex |
| Chronos-2 on NVDA alone, every fifth origin | -0.0008 | 0.927 | 0.0138 | 0.486 | Chronos-2 and TiRex |
| Chronos-2 with SPY as a covariate, every fifth origin | -0.0016 | 0.863 | 0.0027 | 0.903 | Chronos-2 and TiRex |
| TiRex on NVDA alone, every fifth origin | -0.0188 | 0.324 | 0.0037 | 0.868 | Chronos-2 and TiRex |
| TimesFM 2.5 on NVDA alone | -0.0159 | 0.177 | -0.0095 | 0.667 | TimesFM 2.5 |
| TimesFM 2.5 with SPY lagged five days through XReg | -0.0156 | 0.147 | -0.0162 | 0.472 | TimesFM 2.5 |
| Chronos-2 on NVDA alone, all origins | 0.0015 | 0.693 | 0.0190 | 0.341 | TimesFM 2.5 |

No model beats the drift, and the drift is not significantly better than the random walk. TimesFM 2.0, scored zero shot on every fifth origin because of its run time on a CPU, reaches minus 0.0663 for the next day and minus 0.0825 for the week on returns, where the drift scores 0.0046 and 0.0251 on the same 305 origins, and loses to the drift at both horizons (p 0.0397 and 0.0221). Gradient boosting's loss is significantly higher than the drift's at both horizons (Diebold-Mariano p 0.0457 and 0.0044). Always calling up hits 0.546 of days and 0.592 of weeks, and no model calls the sign more often. The only predictable part of the series is the size of the next move. A 90% interval with a fixed variance covers 0.807 of next day returns in the stormiest third of days and 0.933 in the calmest, while an interval that follows recent volatility covers 0.919 and 0.872. The pretrained models' 80% intervals are too narrow, covering 0.744 of next day returns for Chronos-Bolt small and 0.774 for TimesFM 2.0, against 0.817 for an 80% interval built on recent volatility. TabPFN's 80% interval covers 0.743, and 0.700 on stormy days. TabPFN's weekly failure comes from overlapping weekly targets, which make its context look like many copies of the same outcome. Fitted on weeks that do not overlap it scores 0.0193 for the week, still significantly below the drift (p 0.0124), and when a known signal is planted in the next day target it recovers it almost exactly, an R2 of 0.041 for a planted 5% of variance. Chronos-2, scored with TiRex on every fifth origin to keep the run time down, comes closest of the zero shot forecasters, and reading SPY as a covariate makes its weekly forecast significantly worse than the drift (p 0.025). Its 80% interval covers 0.793 of next day returns, level with the 0.810 of the EWMA interval on the same origins. TimesFM 2.5, scored on every origin, is significantly worse than the drift for the week (p 0.018), and adding SPY lagged five days through its XReg regression makes it worse at both horizons (p 0.035 and 0.008). Its 80% interval covers 0.770 of next day returns.

Nine reinforcement learning agents, PPO, A2C and DQN with three seeds each, were trained on 2015 to 2020 and tested on 4 January 2021 to 24 January 2025, after 10 basis points per trade. The interval is a 95% block bootstrap interval for the gap in Sharpe ratio over buy and hold.

| Strategy, 2021 to January 2025 | Total return | Sharpe ratio | Max drawdown | Sharpe gap over buy and hold (95% interval) |
|---|---|---|---|---|
| Buy and hold | 8.053 | 1.283 | -0.663 | |
| 200 day trend rule | 8.709 | 1.463 | -0.416 | 0.179 (-0.302 to 0.719) |
| Majority vote of the nine agents | 10.064 | 1.412 | -0.581 | 0.129 (-0.168 to 0.463) |
| Best agent, PPO with seed 1 | 10.461 | 1.435 | -0.621 | 0.152 (-0.112 to 0.391) |
| Worst agent, DQN with seed 2 | 1.271 | 0.669 | -0.633 | -0.614 (-1.129 to -0.130) |

Every agent held the stock on 0.747 to 0.999 of test days, and six of the nine trailed buy and hold. Against 2,000 random traders with the same exposure and turnover, the agents spread from the 0.1st to the 96th percentile. The vote's lead came from 2022, when it beat buy and hold by 0.171 in summed daily returns.

Over 2 January 2019 to 24 January 2025 the drawdowns notebook compares simple rules after 10 basis points per trade.

| Rule, 2019 to January 2025 | Annual return | Sharpe ratio | Max drawdown | Turnover a year | Cost at which the Sharpe ratio falls to buy and hold |
|---|---|---|---|---|---|
| Buy and hold | 0.800 | 1.384 | -0.663 | 0.165 | |
| 200 day trend | 0.712 | 1.430 | -0.418 | 2.809 | 81.7 bps |
| Volatility target of 40% | 0.680 | 1.478 | -0.500 | 3.828 | above 100 bps |
| 21 day momentum | 0.486 | 1.186 | -0.560 | 22.969 | behind before costs |
| Gradient boosting, weekly sign | 0.393 | 0.960 | -0.678 | 47.756 | behind before costs |

No rule earns more than buy and hold. The two slow rules lose less in 2022 and give part of that back in the 2023 to 2024 rally, where buy and hold's Sharpe ratio of 2.507 leads every rule. Filling at the next open instead of the signal's close costs the momentum rule 0.086 a year and the gradient boosting signal 0.052.

The forward test freezes every model on 27 January 2025 and scores it on 250 origins from then to 23 January 2026, against the drift frozen on the same day. R2 is against the random walk and p is the Diebold-Mariano p value against the frozen drift.

| Frozen model, January 2025 to January 2026 | R2, next day | p against the drift | R2, next week | p against the drift |
|---|---|---|---|---|
| Drift, frozen | 0.0040 | | 0.0209 | |
| Ridge regression | 0.0305 | 0.171 | 0.0215 | 0.885 |
| Gradient boosting | 0.0136 | 0.729 | -0.0679 | 0.268 |
| LSTM | 0.0403 | 0.509 | -0.0483 | 0.136 |
| TabPFN v2 | 0.0105 | 0.476 | 0.0251 | 0.246 |
| Chronos-2 | -0.0061 | 0.082 | -0.0208 | 0.127 |
| TiRex | -0.0356 | 0.026 | -0.0512 | 0.008 |
| TimesFM 2.5 | -0.0450 | 0.051 | -0.0232 | 0.304 |

No model beats the frozen drift by more than the noise on the new year, and the backtest ranking carries over only loosely (rank correlations of 0.381 for the next day and 0.667 for the week across eight models). The EWMA 80% interval covers 0.832 of next day returns and Chronos-2's 0.808. Over the same year buy and hold returned 0.574 with a Sharpe ratio of 1.232 and a drawdown of 0.327. The volatility target returned 0.478 with a Sharpe ratio of 1.333 and a drawdown of 0.230, and its Sharpe lead of 0.102 has a 95% interval from minus 0.328 to 0.443. The 200 day trend, momentum and gradient boosting rules all trailed buy and hold.

## The notebooks

Read the notebooks in this order. Each one reads `data/nvda_spy_daily_returns.csv`, the forward test and the TimesFM 2.5 notebook also read `data/nvda_spy_daily_returns_2025.csv`, and each rebuilds every model it needs, so any notebook also runs on its own. The run times come from the committed run and move with the load on the machine. Running every notebook takes about twenty five minutes on a laptop CPU.

| Notebook | Question it answers | Run time |
|---|---|---|
| [Exploratory Data Analysis](notebooks/Financial_Market_Predictive_Analytics_Exploratory_Data_Analysis_%28EDA%29.ipynb) | Which regimes did NVDA pass through, how fat are the tails, does volatility cluster, and is there any pattern in the sign of the next return? | about 20 seconds |
| [Baselines and Walk Forward Evaluation](notebooks/Financial_Market_Predictive_Analytics_Baselines_and_Walk_Forward_Evaluation.ipynb) | How should a forecast be tested, which baseline sets the bar, and how do price level scores and look ahead mislead? | about 10 seconds |
| [Classical Models from ARIMA and ETS to Prophet](notebooks/Financial_Market_Predictive_Analytics_Classical_Models_ARIMA_ETS_and_Prophet.ipynb) | Do ARIMA, damped trend ETS or Prophet beat the drift, what does a forecast anchored to Prophet's line assume, and do the intervals hold when volatility changes? | about 3 minutes |
| [Gradient Boosting and an LSTM](notebooks/Financial_Market_Predictive_Analytics_Gradient_Boosting_and_an_LSTM.ipynb) | Do flexible models on lagged features beat the drift, how much does shuffled cross validation flatter the trees, and was the price level LSTM of the first version an edge? | about 2 minutes |
| [Reinforcement Learning Agents Against Buy and Hold](notebooks/Financial_Market_Predictive_Analytics_Reinforcement_Learning_Agents_Against_Buy_and_Hold.ipynb) | Do PPO, A2C and DQN agents or the majority vote of the nine beat buy and hold in years kept out of training, and where do the agents rank among random traders? | about 3 to 4 minutes |
| [Drawdowns and Costs Across Regimes](notebooks/Financial_Market_Predictive_Analytics_Drawdowns_Costs_and_Regimes.ipynb) | How deep are the losses of each rule, at what cost does an edge disappear, does it survive a change of regime, and what does a fill at the next open cost? | about 20 seconds |
| [Scoring the Example Days](notebooks/Financial_Market_Predictive_Analytics_Scoring_the_Example_Days.ipynb) | What did the forecasts, the interval and the rules say on the evening before six example days, from an ordinary Tuesday to the January 2025 sell off? | about 15 seconds |
| [Zero Shot Foundation Models](notebooks/Financial_Market_Predictive_Analytics_Zero_Shot_Foundation_Models.ipynb) | Do Chronos-Bolt and TimesFM 2.0, run zero shot, beat the drift, does a larger model help, are their intervals calibrated, and does early stopping rescue gradient boosting? | about 3 minutes |
| [TabPFN on Lagged Features](notebooks/Financial_Market_Predictive_Analytics_TabPFN_on_Lagged_Features.ipynb) | Does TabPFN v2 on the 16 lagged features beat the drift and gradient boosting, do overlapping weekly targets mislead it, and does it find a signal that is planted in the data? | about 5 minutes |
| [Chronos-2 and TiRex with Market Covariates](notebooks/Financial_Market_Predictive_Analytics_Chronos_2_and_TiRex_with_Market_Covariates.ipynb) | Does Chronos-2 with SPY, range, gap and volume as covariates, or TiRex, beat the drift, does the market covariate move the forecast, and are the new intervals calibrated? | about 3 minutes |
| [Forward Test on 2025 Data](notebooks/Financial_Market_Predictive_Analytics_Forward_Test_on_2025_Data.ipynb) | Frozen on 27 January 2025, does any model beat the frozen drift on the following year, did the backtest predict the forward result, did the expected range hold, and did any rule beat buy and hold? | about 2 minutes |
| [TimesFM 2.5 Against the Drift](notebooks/Financial_Market_Predictive_Analytics_TimesFM_2_5_Against_the_Drift.ipynb) | Does TimesFM 2.5, alone or with lagged SPY through XReg, beat the drift and Chronos-2 on the backtest and the forward year, and are its intervals calibrated? | about 2 minutes |

## Quickstart

```bash
make setup       # uv sync --locked into .venv, then download the pinned model weights
make notebooks   # rerun all notebooks in place and keep the outputs
make check       # ruff, then execute every notebook without saving
```

`uv run jupyter lab` opens the notebooks when jupyterlab is installed in `.venv`. The project does not list jupyterlab as a dependency, so on a fresh setup `uv run --with jupyterlab jupyter lab` adds it for that session only. `make help` lists every target. `make models` downloads about 4.5 GB of pinned model weights into the Hugging Face cache once, and the notebooks with pretrained models then read the weights from that cache. `make notebooks` and `make check` set `HF_HUB_OFFLINE`, so no notebook contacts the network. The Makefile and the TabPFN notebook switch off the usage reporting built into the tabpfn package.

## Project structure

```text
Financial-Market-Predictive-Analytics/
├── data/
│   ├── nvda_spy_daily_returns.csv       derived daily returns, 2,531 rows
│   └── nvda_spy_daily_returns_2025.csv  derived daily returns, 254 rows to January 2026
├── notebooks/
│   ├── Financial_Market_Predictive_Analytics_Exploratory_Data_Analysis_(EDA).ipynb
│   ├── Financial_Market_Predictive_Analytics_Baselines_and_Walk_Forward_Evaluation.ipynb
│   ├── Financial_Market_Predictive_Analytics_Classical_Models_ARIMA_ETS_and_Prophet.ipynb
│   ├── Financial_Market_Predictive_Analytics_Gradient_Boosting_and_an_LSTM.ipynb
│   ├── Financial_Market_Predictive_Analytics_Reinforcement_Learning_Agents_Against_Buy_and_Hold.ipynb
│   ├── Financial_Market_Predictive_Analytics_Drawdowns_Costs_and_Regimes.ipynb
│   ├── Financial_Market_Predictive_Analytics_Scoring_the_Example_Days.ipynb
│   ├── Financial_Market_Predictive_Analytics_Zero_Shot_Foundation_Models.ipynb
│   ├── Financial_Market_Predictive_Analytics_TabPFN_on_Lagged_Features.ipynb
│   ├── Financial_Market_Predictive_Analytics_Chronos_2_and_TiRex_with_Market_Covariates.ipynb
│   ├── Financial_Market_Predictive_Analytics_Forward_Test_on_2025_Data.ipynb
│   └── Financial_Market_Predictive_Analytics_TimesFM_2_5_Against_the_Drift.ipynb
├── .gitattributes
├── .gitignore
├── .pre-commit-config.yaml
├── DATA_SOURCES.md
├── Makefile
├── README.md
├── pyproject.toml
└── uv.lock
```

## Tech stack

| Part | Choice |
|---|---|
| Language | Python 3.12 to 3.14 |
| Environment | uv with `uv.lock`, `package = false` |
| Data | pandas, NumPy |
| Statistics | SciPy, statsmodels (ARIMA, exponential smoothing, Ljung-Box) |
| Forecasting | Prophet, scikit-learn (histogram gradient boosting, ridge regression), PyTorch (LSTM) |
| Pretrained forecasters | chronos-forecasting (Chronos-Bolt), transformers (TimesFM 2.0), tabpfn (TabPFN v2), chronos-forecasting (Chronos-2), tirex-ts (TiRex), timesfm with JAX on the CPU for XReg (TimesFM 2.5), weights from the Hugging Face Hub at fixed revisions |
| Reinforcement learning | Gymnasium, stable-baselines3 (PPO, A2C, DQN) |
| Plots | seaborn on matplotlib |
| Notebook execution | Jupyter through nbclient and ipykernel, threadpoolctl |
| Lint and format | ruff, pre-commit |

TabPFN v2 is used under the Prior Labs License 1.1, Built with PriorLabs-TabPFN. Prophet looks for plotly and ipywidgets when it loads, for interactive charts. Neither is used here, and both are listed so that Prophet loads without printing errors.

## What to do with this

Use the walk forward test, the drift and buy and hold as the bar for any new idea about this stock. A forecast that cannot beat the drift on the same 1,521 origins, with a Diebold-Mariano test and the same costs, has no edge worth trading, however good it looks on a price chart or in shuffled cross validation. Use the volatility forecast for what it does well, which is setting the width of tomorrow's likely range and the size of a position, and expect the worst days, such as results days and the January 2025 sell off, to fall far outside any interval built from recent prices.

The limits are plain. The project covers one stock, chosen after one dollar in it had grown to about 245 over the decade, so any rule that leans long looks good here for reasons that would not carry over to a stock picked in advance. The test years are one draw of about six years, dominated by a single bear market and two rallies, and every interval is wide. Costs are a flat 10 basis points per trade, with no taxes, no borrowing, no short positions and no market impact, and the Sharpe ratios assume a risk free rate of zero. Only price, volume and the market index went in. Earnings dates, news and fundamentals, which drive the largest moves, were left out. None of the results is a recommendation to buy, sell or hold NVDA.

Pretrained forecasters do not change any of this. Chronos-Bolt and TimesFM 2.0, run zero shot, score below the drift, and the pretrained intervals cover less than a simple volatility model's. Toto, the newest open model at the time of the zero shot notebook, could not be installed beside the project's other packages, and TimesFM 2.0 was scored on every fifth origin only. TabPFN, a model pretrained on tables, does not change it either. It finds a planted signal of 5% of variance, and finds nothing in the real next day returns. Its weekly forecasts show the one new lesson of these later notebooks. Weekly targets that overlap must never be fed to a model as independent rows, since a model that reads rows as examples takes the overlap for evidence. Reading the market as a covariate does not help either. Chronos-2 with SPY forecasts no better than Chronos-2 without it, and its interval is the first from a pretrained model to match the EWMA range, so either can serve as tomorrow's expected range. Moirai 2.0, planned for that notebook, could not be installed beside the project's other packages and carries a non commercial licence, so TiRex took its place. The forward test settles it as far as one more year can. Frozen on 27 January 2025 and scored on the year that followed, no model beat the frozen drift by more than the noise, and no rule earned more than buy and hold. The EWMA range kept its coverage, 0.832 against a target of 0.80, through the April 2025 shock, and the volatility target cut the year's drawdown from 0.327 to 0.230 for a lower return. Those two are what to use. The forward test is one year, and a second forward year with every model still frozen at January 2025 is the next check. TabPFN-2.5 was left out of it because its licence rules out commercial use of its results. TimesFM 2.5, added once its package reached PyPI, does not change the answer either. It scores below the drift on both the backtest and the forward year, the regression on lagged SPY adds nothing, and its interval is the least calibrated of the pretrained forecasters on stormy days.
