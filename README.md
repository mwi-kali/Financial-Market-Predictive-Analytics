# Financial Market Predictive Analytics

The notebooks ask whether ten years of NVIDIA's daily price history can forecast the stock's return over the next day or the next week well enough to act on, and whether any trading rule built on that history beats buying and holding the stock once costs are paid. Every forecast is made in a walk forward test that uses only data known on the evening it is made, and every model and rule is compared with a random walk, a constant drift and buy and hold, with intervals. The models run from ARIMA and Prophet through gradient boosting, an LSTM and reinforcement learning agents to pretrained forecasters run zero shot, and the final forward tests freeze every model as it stood in January 2025 and score it on the 21 months that followed. NVDA was picked after its rise, so the whole frozen pipeline is also run on a universe fixed in advance, SPY and the nine original Select Sector SPDR funds, which between them hold the S&P 500 and were chosen by no one for how they did.

![Python](https://img.shields.io/badge/python-3.15-blue)

*Educational project. Nothing here is trading or investment advice, and no result in it is a recommendation to buy, sell or hold any security.*

## The question

Can daily price history forecast NVDA's next day or next week well enough to act on, and does any trading rule built on it beat buy and hold after costs?

The short answer is no. Across a backtest from January 2019 to January 2025 and two forward years from January 2025 to October 2026, no forecast beat a constant drift, the mean daily return so far, by more than the noise, and no rule earned more than buy and hold. One output held up everywhere it was tested, a range for tomorrow's move built on an exponentially weighted volatility (EWMA), and a volatility target built on that range traded some return for a smaller drawdown. The same holds on the ten funds fixed in advance. No model beats each fund's drift on the pooled losses, Hansen's test finds no model better than the drift in any period, and no rule held across the funds beats buy and hold, so the answer does not come from picking a stock after its rise.

## The data

Three files of derived daily ratios for NVDA and the SPDR S&P 500 ETF (SPY) are committed, each built the same way from Yahoo Finance prices. `data/nvda_spy_daily_returns.csv` holds 2,531 trading days from 5 January 2015 to 27 January 2025, the history every model is fitted on. `data/nvda_spy_daily_returns_2025.csv` adds 254 days to 30 January 2026, the first forward year, and `data/nvda_spy_daily_returns_2026.csv` adds 189 days to 30 October 2026, the second. Each row has NVDA's close to close log return from adjusted prices, its overnight gap, its high to low range and the change in its volume, and SPY's log return. The prices come from Yahoo Finance, whose terms allow personal use only, so the raw prices are not committed. `data/sector_funds_daily_returns.csv` holds the daily log returns of SPY and the nine sector funds, XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV and XLY, on the same 2,974 trading days, built from the same Yahoo Finance source. `data/fed_funds_rate_daily.csv` holds the effective federal funds rate from FRED, which is public domain, and every trading rule earns it on cash. [DATA_SOURCES.md](DATA_SOURCES.md) gives the one line that fetches the prices, the code that builds each file, the checksums and the limits of the data. Each modelling notebook also writes its backtest forecasts to `reports/`, and the last notebook ranks every model from those files.

## The story

The notebooks are meant to be read in order, and each one picks up the question the one before left open.

**Exploratory data analysis.** One dollar in NVDA grew to 245.1 between January 2015 and January 2025, against 3.5 in SPY, through three falls of more than 30%. Daily returns have an excess kurtosis of 7.04, volatility clusters strongly, and the sign of tomorrow's return shows only a slight reversal (a lag one autocorrelation of minus 0.0632) that changes from year to year.

**Baselines and walk forward evaluation.** The test makes 1,521 forecasts from 2 January 2019, each with only the data known that evening. The drift beats the random walk with an R2 of 0.0050 for the next day and 0.0280 for the week, neither significant by a Diebold-Mariano test, and becomes the bar for every later model. The Clark-West test, built for a model that nests another, rejects a zero mean with p values of 0.0015 and 0.0006, which says the stock rose over the test years and not that the estimated drift forecast well. Scored on the price level, the random walk explains 0.9982 of the variance, which is why a price chart cannot rank forecasts.

**Classical models.** AIC picks ARIMA(0, 0, 0), which is the drift. ARIMA(2, 0, 2), damped trend ETS and Prophet all score at or below it, and an ARIMA interval with a fixed variance covers 0.807 of next day returns in the stormiest third of days against 0.933 in the calmest. An interval built on recent volatility fixes most of that, scores better on the interval score (0.1398 against 0.1463) and removes the runs of misses that the Christoffersen test finds in the fixed one.

**Gradient boosting and an LSTM.** Gradient boosting on 16 lagged features is significantly worse than the drift at both horizons, and a ridge regression on the same features is significantly worse for the week. A small LSTM scores near zero. Shuffled cross validation gives the trees an R2 of 0.0566 on rows where folds in time order give minus 0.0136, and a rebuilt version of the first version's price level LSTM has a mean absolute error eight times that of yesterday's price.

**Reinforcement learning agents.** Nine agents trained on 2015 to 2020 all learned to hold the stock most of the time. The majority vote of the nine led buy and hold in 2021 to January 2025 by a Sharpe ratio of 0.143, inside an interval from minus 0.149 to 0.483, and the whole lead came from 2022.

**Drawdowns, costs and regimes.** No rule earned more than buy and hold over 2019 to January 2025. The 200 day trend rule and a 40% volatility target cut the deepest fall from 0.663 to 0.418 and 0.499, and the fast rules trailed before any cost. With cash earning the federal funds rate, the best Sharpe lead over buy and hold, 0.090 for the volatility target, has a reality check p value of 0.607 across the four rules.

**Scoring the example days.** On the evening before the largest days in the data, every forecast sat near zero and the 90% range missed by 3.50 to 9.79 standard deviations.

**Pretrained forecasters.** Chronos-Bolt and TimesFM 2.0 run zero shot, TabPFN v2 on the lagged features, Chronos-2 with SPY as a covariate, TiRex, and TimesFM 2.5 with lagged SPY through its XReg regression all scored at or below the drift, with the point forecast of each quantile model taken as the mean of its deciles. TabPFN found a planted signal of 5% of variance and nothing in the real data. Its weekly forecasts showed that overlapping weekly targets fed as independent rows mislead a model badly. Chronos-2's interval was the first from a pretrained model to match the EWMA range, and by the interval score it is slightly sharper.

**The forward tests.** Frozen on 27 January 2025, no model beat the frozen drift by more than the noise on either of the next two years, and refitting the trained models on the backtest's schedule changed no conclusion. In the second year NVDA rose 7.3% from 30 January to 30 October, and 13.3% over the days the rules trade, which end on 26 October before a fall of about 5% in the last four days of the month. The drift itself lost to the random walk that year, and the models that departed from it lost more. The EWMA range covered 0.823 of next day returns over both years against a target of 0.80, and the intervals of Chronos-2 and TimesFM 2.5 scored as well on the interval score. Across everything tried, a model confidence set drops only TiRex, and the same frozen pipeline on the ten funds gives the same answer.

## Results

**Forecasts on the backtest.** The forecasts run from 2 January 2019 to 17 January 2025, 1,521 origins for both horizons, with models refitted on an expanding window. R2 is the out of sample R2 against the random walk, so a positive value beats it, and the p value comes from a Diebold-Mariano test against the random walk with a Newey-West variance over 10 lags. Every forecast of Chronos-Bolt, Chronos-2, TiRex and TimesFM 2.5 is the mean of the model's deciles, since squared error rewards the mean and those packages report the median.

| Forecast | R2 next day | p next day | R2 next week | p next week | Notebook |
|---|---|---|---|---|---|
| Drift (the mean return so far) | 0.0050 | 0.1043 | 0.0280 | 0.0753 | Baselines |
| ARIMA(2, 0, 2) | -0.0034 | 0.5821 | 0.0252 | 0.1116 | Classical models |
| Damped trend ETS | 0.0038 | 0.3604 | 0.0073 | 0.4217 | Classical models |
| Prophet (change in its line) | -0.0115 | 0.1214 | -0.0492 | 0.0841 | Classical models |
| Ridge regression on 16 features | 0.0001 | 0.9828 | 0.0233 | 0.1498 | Gradient boosting and LSTM |
| Gradient boosting on 16 features | -0.0150 | 0.1341 | -0.0357 | 0.1649 | Gradient boosting and LSTM |
| LSTM (three seeds averaged) | 0.0026 | 0.7300 | 0.0104 | 0.5721 | Gradient boosting and LSTM |
| Gradient boosting with early stopping on the latest year | -0.0020 | 0.7047 | 0.0091 | 0.6505 | Zero shot foundation models |
| Chronos-Bolt small (zero shot) | -0.0057 | 0.2786 | -0.0018 | 0.9319 | Zero shot foundation models |
| TabPFN v2 on the last 1,000 rows | 0.0069 | 0.2898 | -0.3239 | below 0.0001 | TabPFN on lagged features |
| Chronos-2 on NVDA alone | 0.0003 | 0.946 | 0.0150 | 0.471 | Chronos-2 and TiRex |
| Chronos-2 with SPY | -0.0010 | 0.817 | 0.0044 | 0.841 | Chronos-2 and TiRex |
| TiRex | -0.0208 | 0.039 | -0.0269 | 0.275 | Chronos-2 and TiRex |
| TimesFM 2.5 on NVDA alone | -0.0163 | 0.174 | -0.0143 | 0.528 | TimesFM 2.5 |
| TimesFM 2.5 with SPY lagged five days | -0.0161 | 0.144 | -0.0211 | 0.364 | TimesFM 2.5 |

Against the drift, the losses of gradient boosting (Diebold-Mariano p 0.0457 and 0.0044), Prophet's line (0.0174 and 0.0014), TiRex (0.004 and 0.002) and Chronos-2 with SPY (0.022 and 0.048) are significantly higher at both horizons. The ridge regression (p 0.0144) and TimesFM 2.5 (0.010) are significantly worse for the week, and Chronos-Bolt small (0.0257) and Chronos-2 (0.039) for the next day. ARIMA(2, 0, 2) and the ridge regression nest the drift, and the Clark-West test, which leans toward the larger model, finds no gain from either (p from 0.1587 to 0.9882). TabPFN's weekly score recovers to 0.0193 when it is fitted on weeks that do not overlap. Always calling up hits 0.546 of days and 0.592 of weeks, and no model calls the sign more often.

**The final ranking.** The last notebook ranks every forecaster scored on all backtest origins by its R2 against the drift, the out of sample R2 against the historical mean, on the backtest and on the 435 origins of both forward years, January 2025 to October 2026, with every model frozen on 27 January 2025. The backtest forecasts come from the files in `reports/`. Forecasters are ranked by the number of the four columns in which they stay inside the 90% model confidence set, then by their mean R2.

| Model | Backtest next day | Backtest next week | Forward next day | Forward next week | Columns in the 90% MCS |
|---|---|---|---|---|---|
| Ridge regression | -0.0049 | -0.0048 | 0.0162 | -0.0017 | 4 |
| Drift | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4 |
| TabPFN v2 | 0.0019 | -0.0090 | 0.0024 | 0.0017 | 4 |
| ARIMA(2, 0, 2) | -0.0084 | -0.0028 | 0.0018 | -0.0001 | 4 |
| Gradient boosting with early stopping | -0.0070 | -0.0194 | 0.0114 | 0.0001 | 4 |
| Damped trend ETS | -0.0012 | -0.0213 | 0.0083 | -0.0207 | 4 |
| Random walk | -0.0050 | -0.0288 | -0.0015 | -0.0112 | 4 |
| Chronos-2 | -0.0047 | -0.0134 | -0.0091 | -0.0362 | 4 |
| Chronos-Bolt small | -0.0107 | -0.0306 | -0.0056 | -0.0302 | 4 |
| LSTM | -0.0024 | -0.0181 | 0.0180 | -0.0756 | 4 |
| Gradient boosting | -0.0200 | -0.0655 | 0.0085 | -0.0573 | 4 |
| Chronos-2 with SPY | -0.0060 | -0.0243 | -0.0415 | -0.0646 | 4 |
| TimesFM 2.5 | -0.0214 | -0.0435 | -0.0328 | -0.0713 | 4 |
| Prophet (change in its line) | -0.0165 | -0.0794 | -0.0183 | -0.0957 | 4 |
| TiRex | -0.0259 | -0.0564 | -0.0266 | -0.0812 | 3 |

Every forecaster but TiRex stays inside the 90% model confidence set in all four columns, and TiRex drops out only for the week on the forward years. No forecaster beats the drift by Hansen's SPA test, with p values from 0.346 to 1.000 across the backtest and each forward year. Ridge regression tops the mean only through its forward next day score. Its weekly loss was significantly higher than the drift's in the backtest (p 0.0144) and in the second forward year (p 0.004), and on the forward years single tests find Chronos-2, TiRex, TimesFM 2.5 and the LSTM significantly worse than the drift for the week. Among fifteen forecasters, losses of that size are within what chance produces, which is what the model confidence set says.

**The same test on ten funds fixed in advance.** The last notebook runs the frozen pipeline on each of SPY and the nine sector funds with no change of settings and pools the funds, with each fund's squared errors scaled by those of its own random walk. The table gives the pooled R2 against each fund's drift, the number of funds in which the model beats its drift, and the pooled Diebold-Mariano p value against the drift.

| Model | Backtest next day | Backtest next week | Forward next day | Forward next week | Funds ahead of the drift (of 40) |
|---|---|---|---|---|---|
| Random walk | -0.0007 | -0.0045 | -0.0015 | -0.0089 | 4 |
| ARIMA(2, 0, 2) | -0.0117 | -0.0024 | -0.0156 | 0.0025 | 8 |
| Ridge regression on 10 features | -0.0028 | -0.0192 | 0.0047 | 0.0090 | 18 |
| Gradient boosting on 10 features | -0.0272 | -0.0486 | -0.0190 | -0.0486 | 2 |
| Chronos-2 | -0.0085 | -0.0191 | -0.0240 | -0.1011 | 1 |
| TimesFM 2.5 | -0.0403 | -0.1123 | -0.0399 | -0.1087 | 0 |

The drift beats the random walk in nine of the ten funds in each period, though pooled the gain is within the noise (p from 0.389 to 0.496). On the backtest every model trails the drift, and gradient boosting's next day loss is significantly higher in all ten funds. On the forward years the ridge regression leads the drift in eight funds at both horizons, by a pooled 0.0047 and 0.0090 that is not significant (p 0.289 and 0.324), after trailing it in nine funds on the backtest. Hansen's SPA test finds no model better than the drift in any of the four columns (p from 0.308 to 1.000), and the 90% model confidence set drops only gradient boosting and, for the forward week, TimesFM 2.5.

**Trading rules after 10 basis points per trade.** Buy and hold sets the bar in every period. The backtest runs from 2019 to January 2025 and the forward columns cover both years together. Cash earns the effective federal funds rate, and every Sharpe ratio is the Sharpe ratio of the return over that rate.

| Rule | Backtest annual return | Backtest Sharpe | Backtest max drawdown | Forward total return | Forward Sharpe | Forward max drawdown |
|---|---|---|---|---|---|---|
| Buy and hold | 0.800 | 1.337 | -0.663 | 0.783 | 0.902 | -0.327 |
| 200 day trend | 0.722 | 1.387 | -0.418 | 0.350 | 0.568 | -0.194 |
| Volatility target of 40% | 0.687 | 1.428 | -0.499 | 0.687 | 0.914 | -0.228 |
| 21 day momentum | 0.497 | 1.141 | -0.559 | 0.055 | 0.117 | -0.287 |
| Gradient boosting (weekly sign) | 0.401 | 0.919 | -0.677 | 0.175 | 0.329 | -0.314 |

On the forward years the volatility target's Sharpe lead over buy and hold is 0.012, with a 95% block bootstrap interval from minus 0.254 to 0.251. White's reality check gives the best lead among the four rules a p value of 0.607 in the backtest and 0.819 on the forward years, Held in equal weights across the ten funds, buy and hold earned 0.156 a year on the backtest and 0.151 on the forward years, more than any rule, and the best Sharpe lead among the three rules there has a reality check p value of 0.576 and 0.684. On the reinforcement learning test years, 2021 to January 2025, the majority vote of nine agents returned 10.414 against 8.053 for buy and hold, with a Sharpe ratio of 1.369 against 1.226.

## The notebooks

Read the notebooks in this order. Each one rebuilds every model it needs from the committed data, so any notebook also runs on its own. The forward test and the last notebook also read the backtest forecasts saved in `reports/`, so after a change to a modelling notebook, rerun it before those two. The run times come from the committed run, made on a laptop CPU shared with other work, and move with the load on the machine. Running every notebook took about nine hours on that shared machine, most of it in the last notebook's ten fund run.

| Notebook | Question it answers | Run time |
|---|---|---|
| [Exploratory Data Analysis](notebooks/Financial_Market_Predictive_Analytics_Exploratory_Data_Analysis_%28EDA%29.ipynb) | Which regimes did NVDA pass through, how fat are the tails, does volatility cluster, and is there any pattern in the sign of the next return? | about 10 seconds |
| [Baselines and Walk Forward Evaluation](notebooks/Financial_Market_Predictive_Analytics_Baselines_and_Walk_Forward_Evaluation.ipynb) | How should a forecast be tested, which baseline sets the bar, and how do price level scores and look ahead mislead? | about 5 seconds |
| [Classical Models from ARIMA and ETS to Prophet](notebooks/Financial_Market_Predictive_Analytics_Classical_Models_ARIMA_ETS_and_Prophet.ipynb) | Do ARIMA, damped trend ETS or Prophet beat the drift, what does a forecast anchored to Prophet's line assume, and do the intervals hold when volatility changes? | about 2 minutes |
| [Gradient Boosting and an LSTM](notebooks/Financial_Market_Predictive_Analytics_Gradient_Boosting_and_an_LSTM.ipynb) | Do flexible models on lagged features beat the drift, how much does shuffled cross validation flatter the trees, and was the price level LSTM of the first version an edge? | about 1 minute |
| [Reinforcement Learning Agents Against Buy and Hold](notebooks/Financial_Market_Predictive_Analytics_Reinforcement_Learning_Agents_Against_Buy_and_Hold.ipynb) | Do PPO, A2C and DQN agents or the majority vote of the nine beat buy and hold in years kept out of training, and where do the agents rank among random traders? | about 5 minutes |
| [Drawdowns and Costs Across Regimes](notebooks/Financial_Market_Predictive_Analytics_Drawdowns_Costs_and_Regimes.ipynb) | How deep are the losses of each rule, at what cost does an edge disappear, does it survive a change of regime, and what does a fill at the next open cost? | about 15 seconds |
| [Scoring the Example Days](notebooks/Financial_Market_Predictive_Analytics_Scoring_the_Example_Days.ipynb) | What did the forecasts, the interval and the rules say on the evening before six example days, from an ordinary Tuesday to the January 2025 sell off? | about 10 seconds |
| [Zero Shot Foundation Models](notebooks/Financial_Market_Predictive_Analytics_Zero_Shot_Foundation_Models.ipynb) | Do Chronos-Bolt and TimesFM 2.0, run zero shot, beat the drift, does a larger model help, are their intervals calibrated, and does early stopping rescue gradient boosting? | about 8 minutes |
| [TabPFN on Lagged Features](notebooks/Financial_Market_Predictive_Analytics_TabPFN_on_Lagged_Features.ipynb) | Does TabPFN v2 on the 16 lagged features beat the drift and gradient boosting, do overlapping weekly targets mislead it, and does it find a signal that is planted in the data? | about 7 minutes |
| [Chronos-2 and TiRex with Market Covariates](notebooks/Financial_Market_Predictive_Analytics_Chronos_2_and_TiRex_with_Market_Covariates.ipynb) | Does Chronos-2 with SPY, range, gap and volume as covariates, or TiRex, beat the drift, does the market covariate move the forecast, and are the new intervals calibrated? | about 29 minutes |
| [Forward Test on 2025 Data](notebooks/Financial_Market_Predictive_Analytics_Forward_Test_on_2025_Data.ipynb) | Frozen on 27 January 2025, does any model beat the frozen drift on the following year, did the backtest predict the forward result, did the expected range hold, and did any rule beat buy and hold? | about 6 minutes |
| [TimesFM 2.5 Against the Drift](notebooks/Financial_Market_Predictive_Analytics_TimesFM_2_5_Against_the_Drift.ipynb) | Does TimesFM 2.5, alone or with lagged SPY through XReg, beat the drift and Chronos-2 on the backtest and the forward year, and are its intervals calibrated? | about 10 minutes |
| [The Second Forward Test and Where the Project Ends Up](notebooks/Financial_Market_Predictive_Analytics_The_Second_Forward_Test_and_Where_the_Project_Ends_Up.ipynb) | Do the frozen models, the range and the rules hold on a second forward year, does refitting change that, how does everything rank once the number of forecasters is allowed for, do ten funds fixed in advance give the same answer, and what is left to use? | about 8 hours |

## Quickstart

```bash
make setup       # uv sync --locked into .venv, then download the pinned model weights
make notebooks   # rerun all notebooks in place and keep the outputs
make check       # ruff, then execute every notebook without saving
```

`uv run jupyter lab` opens the notebooks when jupyterlab is installed in `.venv`. The project does not list jupyterlab as a dependency, so on a fresh setup `uv run --with jupyterlab jupyter lab` adds it for that session only. `make help` lists every target. `make models` downloads about 4.5 GB of pinned model weights into the Hugging Face cache once, and the notebooks with pretrained models then read the weights from that cache. `make notebooks` and `make check` set `HF_HUB_OFFLINE`, so no notebook contacts the network, and switch off the usage reporting built into the tabpfn package.

## Project structure

```text
Financial-Market-Predictive-Analytics/
├── data/
│   ├── nvda_spy_daily_returns.csv       derived daily returns, 2,531 rows to January 2025
│   ├── nvda_spy_daily_returns_2025.csv  derived daily returns, 254 rows to January 2026
│   ├── nvda_spy_daily_returns_2026.csv  derived daily returns, 189 rows to October 2026
│   └── fed_funds_rate_daily.csv         effective federal funds rate, 3,224 days from 2018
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
│   ├── Financial_Market_Predictive_Analytics_TimesFM_2_5_Against_the_Drift.ipynb
│   └── Financial_Market_Predictive_Analytics_The_Second_Forward_Test_and_Where_the_Project_Ends_Up.ipynb
├── reports/
│   └── backtest_forecasts_*.csv         walk forward forecasts of every model, written by seven notebooks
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
| Language | Python 3.15, on which every notebook was run (the lock resolves for 3.12 and later) |
| Environment | uv with `uv.lock`, `package = false` |
| Data | pandas, NumPy |
| Statistics | SciPy, statsmodels (ARIMA, exponential smoothing, Ljung-Box), and NumPy for the Clark-West, Kupiec and Christoffersen tests, the model confidence set, Hansen's SPA test, the reality check and the deflated Sharpe ratio |
| Forecasting | Prophet, scikit-learn (histogram gradient boosting, ridge regression), PyTorch (LSTM) |
| Reinforcement learning | Gymnasium, stable-baselines3 (PPO, A2C, DQN) |
| Pretrained forecasters | chronos-forecasting (Chronos-Bolt, Chronos-2), transformers (TimesFM 2.0), timesfm with JAX on the CPU (TimesFM 2.5), tabpfn (TabPFN v2), tirex-ts (TiRex), weights from the Hugging Face Hub at fixed revisions |
| Plots | seaborn on matplotlib |
| Notebook execution | Jupyter through nbclient and ipykernel, threadpoolctl |
| Lint and format | ruff, pre-commit |

TabPFN v2 is used under the Prior Labs License 1.1, Built with PriorLabs-TabPFN. Prophet looks for plotly and ipywidgets when it loads, for interactive charts. Neither is used here, and both are listed so that Prophet loads without printing errors. transformers is held below 5.20, because 5.20 imports a part of PyTorch that logs a notice on every import on macOS.

## What to do with this

Use the walk forward test, the drift and buy and hold as the bar for any new idea about this stock. A forecast that cannot beat the drift on the same origins, with a Diebold-Mariano test, a Clark-West test where one model nests the other, a model confidence set over everything tried and the same costs, has no edge worth trading, however good it looks on a price chart or in shuffled cross validation. For a forecast of the return, use the drift. For the size of tomorrow's likely move, use the EWMA range, which held its coverage in the backtest and both forward years. Chronos-2's interval scores as well and needs pinned model weights to do it. For holding the stock, buy and hold earned the most, and a volatility target built on the EWMA range is the way to give up some return for a drawdown smaller by a quarter to a third.

Do not use the forecasts that move the most, gradient boosting with fixed rounds, Prophet's line, the LSTM on weeks and the pretrained forecasters run zero shot, or the fast trading rules, all of which trailed the drift or buy and hold. Do not trust a backtest that scores the price level, shuffles overlapping targets across folds, or fits anything on the whole sample.

The limits are plain. The detailed study covers one stock, NVDA, chosen after one dollar in it had grown to about 245 over the decade, so any rule that leans long looks good on it for reasons that would not carry over. The ten funds fixed in advance remove that choice and give the same answer, but funds are diversified and smoother than single stocks, so a universe of single stocks chosen in advance and free of survivors would be the next test. The backtest is one draw of about six years and the forward tests add 21 months, and every interval is wide. Costs are a flat 10 basis points per trade, with no taxes, no borrowing and no short positions. NVDA trades so heavily that a position small next to its daily volume pays a fraction of that cost in spread and moves the price by a negligible amount, so no capacity is estimated. Cash earns the effective federal funds rate. Only price, volume and the market index went in. Earnings dates, news and fundamentals, which drive the largest moves, were left out. Moirai 2.0, Toto, TabPFN-2.5 and TimesFM 3.0 were planned and left out, the first two because the packages could not be installed beside the project's environment and the last two because the licences of both rule out commercial use. Single stocks chosen in advance and the dates of results added to the expected range are the open questions. None of the results is a recommendation to buy, sell or hold NVDA.
