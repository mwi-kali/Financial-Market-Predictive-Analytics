# Financial Market Predictive Analytics

The notebooks ask whether ten years of NVIDIA's daily price history can forecast the stock's return over the next day or the next week well enough to act on, and whether any trading rule built on that history beats buying and holding the stock once costs are paid. Every forecast is made in a walk forward test that uses only data known on the evening it is made, and every model and rule is compared with a random walk, a constant drift and buy and hold, with intervals. The models run from ARIMA and Prophet through gradient boosting, an LSTM and reinforcement learning agents to pretrained forecasters run zero shot, and the final forward tests freeze every model as it stood in January 2025 and score it on the 21 months that followed.

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue)

*Educational project. Nothing here is trading or investment advice, and no result in it is a recommendation to buy, sell or hold any security.*

## The question

Can daily price history forecast NVDA's next day or next week well enough to act on, and does any trading rule built on it beat buy and hold after costs?

The short answer is no. Across a backtest from January 2019 to January 2025 and two forward years from January 2025 to October 2026, no forecast beat a constant drift, the mean daily return so far, by more than the noise, and no rule earned more than buy and hold. One output held up everywhere it was tested, a range for tomorrow's move built on an exponentially weighted volatility (EWMA), and a volatility target built on that range traded some return for a smaller drawdown.

## The data

Three files of derived daily ratios for NVDA and the SPDR S&P 500 ETF (SPY) are committed, each built the same way from Yahoo Finance prices. `data/nvda_spy_daily_returns.csv` holds 2,531 trading days from 5 January 2015 to 27 January 2025, the history every model is fitted on. `data/nvda_spy_daily_returns_2025.csv` adds 254 days to 30 January 2026, the first forward year, and `data/nvda_spy_daily_returns_2026.csv` adds 189 days to 30 October 2026, the second. Each row has NVDA's close to close log return from adjusted prices, its overnight gap, its high to low range and the change in its volume, and SPY's log return. The prices come from Yahoo Finance, whose terms allow personal use only, so the raw prices are not committed. [DATA_SOURCES.md](DATA_SOURCES.md) gives the one line that fetches the prices, the code that builds each file, the checksums and the limits of the data.

## The story

The notebooks are meant to be read in order, and each one picks up the question the one before left open.

**Exploratory data analysis.** One dollar in NVDA grew to 245.1 between January 2015 and January 2025, against 3.5 in SPY, through three falls of more than 30%. Daily returns have an excess kurtosis of 7.04, volatility clusters strongly, and the sign of tomorrow's return shows only a slight reversal (a lag one autocorrelation of minus 0.0632) that changes from year to year.

**Baselines and walk forward evaluation.** The test makes 1,521 forecasts from 2 January 2019, each with only the data known that evening. The drift beats the random walk with an R2 of 0.0050 for the next day and 0.0280 for the week, neither significant, and becomes the bar for every later model. Scored on the price level, the random walk explains 0.9982 of the variance, which is why a price chart cannot rank forecasts.

**Classical models.** AIC picks ARIMA(0, 0, 0), which is the drift. ARIMA(2, 0, 2), damped trend ETS and Prophet all score at or below it, and an ARIMA interval with a fixed variance covers 0.807 of next day returns in the stormiest third of days against 0.933 in the calmest. An interval built on recent volatility fixes most of that.

**Gradient boosting and an LSTM.** Gradient boosting on 16 lagged features is significantly worse than the drift at both horizons. A small LSTM scores near zero. Shuffled cross validation gives the trees an R2 of 0.0566 on rows where folds in time order give minus 0.0136, and a rebuilt version of the first version's price level LSTM has a mean absolute error eight times that of yesterday's price.

**Reinforcement learning agents.** Nine agents trained on 2015 to 2020 all learned to hold the stock most of the time. The majority vote of the nine led buy and hold in 2021 to January 2025 by a Sharpe ratio of 0.143, inside an interval from minus 0.149 to 0.482, and the whole lead came from 2022.

**Drawdowns, costs and regimes.** No rule earned more than buy and hold over 2019 to January 2025. The 200 day trend rule and a 40% volatility target cut the deepest fall from 0.663 to 0.418 and 0.500, and the fast rules trailed before any cost.

**Scoring the example days.** On the evening before the largest days in the data, every forecast sat near zero and the 90% range missed by 3.50 to 9.79 standard deviations.

**Pretrained forecasters.** Chronos-Bolt and TimesFM 2.0 run zero shot, TabPFN v2 on the lagged features, Chronos-2 with SPY as a covariate, TiRex, and TimesFM 2.5 with lagged SPY through its XReg regression all scored at or below the drift. TabPFN found a planted signal of 5% of variance and nothing in the real data. Its weekly forecasts showed that overlapping weekly targets fed as independent rows mislead a model badly. Chronos-2's interval was the first from a pretrained model to come close to the EWMA range.

**The forward tests.** Frozen on 27 January 2025, no model beat the frozen drift by more than the noise on either of the next two years. In the second year, when NVDA rose only 7.3%, the drift itself lost to the random walk, and the models that departed from it lost more. The EWMA range covered 0.823 of next day returns over both years against a target of 0.80.

## Results

**Forecasts on the backtest.** The forecasts run from 2 January 2019 to 17 January 2025, 1,521 origins for both horizons, with models refitted on an expanding window. R2 is the out of sample R2 against the random walk, so a positive value beats it, and the p value comes from a Diebold-Mariano test against the random walk with a Newey-West variance over 10 lags.

| Forecast | R2, next day | p, next day | R2, next week | p, next week | Notebook |
|---|---|---|---|---|---|
| Drift, the mean return so far | 0.0050 | 0.1043 | 0.0280 | 0.0753 | Baselines |
| ARIMA(2, 0, 2) | -0.0034 | 0.5821 | 0.0252 | 0.1116 | Classical models |
| Damped trend ETS | 0.0038 | 0.3604 | 0.0073 | 0.4217 | Classical models |
| Prophet, change in its line | -0.0115 | 0.1214 | -0.0492 | 0.0841 | Classical models |
| Ridge regression on 16 features | 0.0001 | 0.9828 | 0.0233 | 0.1498 | Gradient boosting and LSTM |
| Gradient boosting on 16 features | -0.0150 | 0.1341 | -0.0357 | 0.1649 | Gradient boosting and LSTM |
| LSTM, three seeds averaged | 0.0026 | 0.7300 | 0.0104 | 0.5721 | Gradient boosting and LSTM |
| Gradient boosting with early stopping on the latest year | -0.0020 | 0.7047 | 0.0091 | 0.6505 | Zero shot foundation models |
| Chronos-Bolt small, zero shot | -0.0068 | 0.1945 | -0.0036 | 0.8564 | Zero shot foundation models |
| TabPFN v2 on the last 1,000 rows | 0.0069 | 0.2898 | -0.3239 | below 0.0001 | TabPFN on lagged features |
| Chronos-2 on NVDA alone | 0.0015 | 0.693 | 0.0190 | 0.341 | TimesFM 2.5 |
| TimesFM 2.5 on NVDA alone | -0.0159 | 0.177 | -0.0095 | 0.667 | TimesFM 2.5 |
| TimesFM 2.5 with SPY lagged five days | -0.0156 | 0.147 | -0.0162 | 0.472 | TimesFM 2.5 |

Gradient boosting's loss is significantly higher than the drift's at both horizons (Diebold-Mariano p 0.0457 and 0.0044), and so is TimesFM 2.5's weekly loss (p 0.018). TabPFN's weekly score recovers to 0.0193 when it is fitted on weeks that do not overlap. Always calling up hits 0.546 of days and 0.592 of weeks, and no model calls the sign more often.

**The final ranking.** The last notebook ranks every forecaster scored on all backtest origins by its R2 on the backtest and on the 435 origins of both forward years, January 2025 to October 2026, with every model frozen on 27 January 2025.

| Model | Backtest, next day | Backtest, next week | Forward, next day | Forward, next week |
|---|---|---|---|---|
| Ridge regression | 0.0001 | 0.0233 | 0.0176 | 0.0094 |
| Drift | 0.0050 | 0.0280 | 0.0015 | 0.0111 |
| TabPFN v2 | 0.0069 | 0.0193 | 0.0039 | 0.0128 |
| ARIMA(2, 0, 2) | -0.0034 | 0.0252 | 0.0033 | 0.0109 |
| Gradient boosting, early stopping | -0.0020 | 0.0091 | 0.0129 | 0.0112 |
| Damped trend ETS | 0.0038 | 0.0073 | 0.0098 | -0.0094 |
| Chronos-2 | 0.0015 | 0.0190 | -0.0075 | -0.0283 |
| LSTM | 0.0026 | 0.0104 | 0.0195 | -0.0637 |
| Chronos-Bolt small | -0.0068 | -0.0036 | -0.0048 | -0.0223 |
| Gradient boosting | -0.0150 | -0.0357 | 0.0099 | -0.0456 |
| TimesFM 2.5 | -0.0159 | -0.0095 | -0.0298 | -0.0504 |
| Prophet, change in its line | -0.0115 | -0.0492 | -0.0168 | -0.0835 |

The top five all forecast a small, nearly constant positive return, which is the drift with a little noise, and no test in the project found any of the five better than the drift. On the forward years Chronos-Bolt small, Chronos-2, TiRex and the LSTM are significantly worse than the drift for the week.

**Trading rules after 10 basis points per trade.** Buy and hold sets the bar in every period.

| Rule | Backtest 2019 to January 2025, annual return | Backtest Sharpe | Backtest max drawdown | Forward, both years, total return | Forward Sharpe | Forward max drawdown |
|---|---|---|---|---|---|---|
| Buy and hold | 0.800 | 1.384 | -0.663 | 0.783 | 0.997 | -0.327 |
| 200 day trend | 0.712 | 1.430 | -0.418 | 0.334 | 0.669 | -0.194 |
| Volatility target of 40% | 0.680 | 1.478 | -0.500 | 0.676 | 1.016 | -0.230 |
| 21 day momentum | 0.486 | 1.186 | -0.560 | 0.025 | 0.198 | -0.292 |
| Gradient boosting, weekly sign | 0.393 | 0.960 | -0.678 | 0.162 | 0.415 | -0.318 |

On the forward years the volatility target's Sharpe lead over buy and hold is 0.019, with a 95% block bootstrap interval from minus 0.246 to 0.260. On the reinforcement learning test years, 2021 to January 2025, the majority vote of nine agents returned 10.349 against 8.053 for buy and hold, with a Sharpe ratio of 1.426 against 1.283.

## The notebooks

Read the notebooks in this order. Each one rebuilds every model it needs from the committed data, so any notebook also runs on its own. The run times come from the committed run and move with the load on the machine, and running every notebook takes about fifteen minutes on a laptop CPU.

| Notebook | Question it answers | Run time |
|---|---|---|
| [Exploratory Data Analysis](notebooks/Financial_Market_Predictive_Analytics_Exploratory_Data_Analysis_%28EDA%29.ipynb) | Which regimes did NVDA pass through, how fat are the tails, does volatility cluster, and is there any pattern in the sign of the next return? | about 10 seconds |
| [Baselines and Walk Forward Evaluation](notebooks/Financial_Market_Predictive_Analytics_Baselines_and_Walk_Forward_Evaluation.ipynb) | How should a forecast be tested, which baseline sets the bar, and how do price level scores and look ahead mislead? | about 10 seconds |
| [Classical Models, ARIMA, ETS and Prophet](notebooks/Financial_Market_Predictive_Analytics_Classical_Models_ARIMA_ETS_and_Prophet.ipynb) | Do ARIMA, damped trend ETS or Prophet beat the drift, what does a forecast anchored to Prophet's line assume, and do the intervals hold when volatility changes? | about 2 minutes |
| [Gradient Boosting and an LSTM](notebooks/Financial_Market_Predictive_Analytics_Gradient_Boosting_and_an_LSTM.ipynb) | Do flexible models on lagged features beat the drift, how much does shuffled cross validation flatter the trees, and was the price level LSTM of the first version an edge? | about 1 minute |
| [Reinforcement Learning Agents Against Buy and Hold](notebooks/Financial_Market_Predictive_Analytics_Reinforcement_Learning_Agents_Against_Buy_and_Hold.ipynb) | Do PPO, A2C and DQN agents or the majority vote of the nine beat buy and hold in years kept out of training, and where do the agents rank among random traders? | about 2 minutes |
| [Drawdowns, Costs and Regimes](notebooks/Financial_Market_Predictive_Analytics_Drawdowns_Costs_and_Regimes.ipynb) | How deep are the losses of each rule, at what cost does an edge disappear, does it survive a change of regime, and what does a fill at the next open cost? | about 15 seconds |
| [Scoring the Example Days](notebooks/Financial_Market_Predictive_Analytics_Scoring_the_Example_Days.ipynb) | What did the forecasts, the interval and the rules say on the evening before six example days, from an ordinary Tuesday to the January 2025 sell off? | about 10 seconds |
| [Zero Shot Foundation Models](notebooks/Financial_Market_Predictive_Analytics_Zero_Shot_Foundation_Models.ipynb) | Do Chronos-Bolt and TimesFM 2.0, run zero shot, beat the drift, does a larger model help, are their intervals calibrated, and does early stopping rescue gradient boosting? | about 2 minutes |
| [TabPFN on Lagged Features](notebooks/Financial_Market_Predictive_Analytics_TabPFN_on_Lagged_Features.ipynb) | Does TabPFN v2 on the 16 lagged features beat the drift and gradient boosting, do overlapping weekly targets mislead it, and does it find a signal that is planted in the data? | about 3 minutes |
| [Chronos-2 and TiRex with Market Covariates](notebooks/Financial_Market_Predictive_Analytics_Chronos_2_and_TiRex_with_Market_Covariates.ipynb) | Does Chronos-2 with SPY, range, gap and volume as covariates, or TiRex, beat the drift, does the market covariate move the forecast, and are the new intervals calibrated? | about 1 minute |
| [Forward Test on 2025 Data](notebooks/Financial_Market_Predictive_Analytics_Forward_Test_on_2025_Data.ipynb) | Frozen on 27 January 2025, does any model beat the frozen drift on the following year, did the backtest predict the forward result, did the expected range hold, and did any rule beat buy and hold? | about 1 minute |
| [TimesFM 2.5 Against the Drift](notebooks/Financial_Market_Predictive_Analytics_TimesFM_2_5_Against_the_Drift.ipynb) | Does TimesFM 2.5, alone or with lagged SPY through XReg, beat the drift and Chronos-2 on the backtest and the forward year, and are its intervals calibrated? | about 2 minutes |
| [The Second Forward Test and Where the Project Ends Up](notebooks/Financial_Market_Predictive_Analytics_The_Second_Forward_Test_and_Where_the_Project_Ends_Up.ipynb) | Do the frozen models, the range and the rules hold on a second forward year, how does everything rank across the backtest and both forward years, and what is left to use? | about 2 minutes |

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
│   └── nvda_spy_daily_returns_2026.csv  derived daily returns, 189 rows to October 2026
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
| Language | Python 3.12 to 3.15 |
| Environment | uv with `uv.lock`, `package = false` |
| Data | pandas, NumPy |
| Statistics | SciPy, statsmodels (ARIMA, exponential smoothing, Ljung-Box) |
| Forecasting | Prophet, scikit-learn (histogram gradient boosting, ridge regression), PyTorch (LSTM) |
| Reinforcement learning | Gymnasium, stable-baselines3 (PPO, A2C, DQN) |
| Pretrained forecasters | chronos-forecasting (Chronos-Bolt, Chronos-2), transformers (TimesFM 2.0), timesfm with JAX on the CPU (TimesFM 2.5), tabpfn (TabPFN v2), tirex-ts (TiRex), weights from the Hugging Face Hub at fixed revisions |
| Plots | seaborn on matplotlib |
| Notebook execution | Jupyter through nbclient and ipykernel, threadpoolctl |
| Lint and format | ruff, pre-commit |

TabPFN v2 is used under the Prior Labs License 1.1, Built with PriorLabs-TabPFN. Prophet looks for plotly and ipywidgets when it loads, for interactive charts. Neither is used here, and both are listed so that Prophet loads without printing errors. transformers is held below 5.20, because 5.20 imports a part of PyTorch that logs a notice on every import on macOS.

## What to do with this

Use the walk forward test, the drift and buy and hold as the bar for any new idea about this stock. A forecast that cannot beat the drift on the same origins, with a Diebold-Mariano test and the same costs, has no edge worth trading, however good it looks on a price chart or in shuffled cross validation. For a forecast of the return, use the drift. For the size of tomorrow's likely move, use the EWMA range, the one output that held its coverage in the backtest and both forward years. For holding the stock, buy and hold earned the most, and a volatility target built on the EWMA range is the way to give up some return for a drawdown smaller by a quarter to a third.

Do not use the forecasts that move the most, gradient boosting with fixed rounds, Prophet's line, the LSTM on weeks and the pretrained forecasters run zero shot, or the fast trading rules, all of which trailed the drift or buy and hold. Do not trust a backtest that scores the price level, shuffles overlapping targets across folds, or fits anything on the whole sample.

The limits are plain. The project covers one stock, chosen after one dollar in it had grown to about 245 over the decade, so any rule that leans long looks good here for reasons that would not carry over to a stock picked in advance. The backtest is one draw of about six years and the forward tests add 21 months, and every interval is wide. Costs are a flat 10 basis points per trade, with no taxes, no borrowing, no short positions and no market impact, and the Sharpe ratios assume a risk free rate of zero. Only price, volume and the market index went in. Earnings dates, news and fundamentals, which drive the largest moves, were left out. Moirai 2.0, Toto, TabPFN-2.5 and TimesFM 3.0 were planned and left out, the first two because the packages could not be installed beside the project's environment and the last two because the licences of both rule out commercial use. Testing the same frozen setup on stocks chosen in advance, and adding the dates of results to the expected range, are the open questions. None of the results is a recommendation to buy, sell or hold NVDA.
