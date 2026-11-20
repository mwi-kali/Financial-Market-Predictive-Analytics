# Data sources

## NVDA and SPY daily returns (`nvda_spy_daily_returns.csv`)

| | |
|---|---|
| File | `data/nvda_spy_daily_returns.csv`, 2,531 rows and 6 columns, 171,839 bytes, LF line endings, committed |
| What it is | Daily ratios derived from the prices of NVIDIA Corporation (NVDA, Nasdaq) and the SPDR S&P 500 ETF Trust (SPY, NYSE Arca), one row per trading day from 5 January 2015 to 27 January 2025 |
| Source | Yahoo Finance daily history, read through the chart endpoint `https://query1.finance.yahoo.com/v8/finance/chart/<ticker>` with dividends and splits, the same data the `yfinance` package downloads |
| Terms | Yahoo's terms of service allow personal use of the data and do not allow redistributing it. The `yfinance` documentation says the same and points to those terms |
| What is committed | Log returns and log ratios only, rounded to eight decimals. No price level and no volume level is committed |
| Accessed | January 28, 2025, prices up to the close of 27 January 2025 |
| SHA 256 | `03288970550e1ca8a40ace2b566cc985f774c0a78f34ac7a0997efb113b6d8e6` |

The raw prices are not in the repository because Yahoo's terms do not allow republishing the prices. The committed file keeps only the ratios the notebooks need, so the notebooks run offline. Compounding the returns rebuilds a price index that starts at 1 on 2 January 2015, which is what every chart of the price in the notebooks shows. Anyone who reuses the derived file outside this project should check Yahoo's terms first.

The raw prices can be fetched again with one line.

```bash
uv run --with yfinance==0.2.52 python -c "import yfinance as yf; yf.download(['NVDA', 'SPY'], start='2015-01-02', end='2025-01-28', auto_adjust=False).to_csv('prices.csv')"
```

The committed file is then rebuilt from `prices.csv` with pandas.

```python
import numpy as np
import pandas as pd

prices = pd.read_csv("prices.csv", header=[0, 1], index_col=0, parse_dates=True)
derived = pd.DataFrame(
    {
        "nvda_log_return": np.log(prices["Adj Close"]["NVDA"]).diff(),
        "nvda_log_gap": np.log(prices["Open"]["NVDA"] / prices["Close"]["NVDA"].shift(1)),
        "nvda_log_range": np.log(prices["High"]["NVDA"] / prices["Low"]["NVDA"]),
        "nvda_log_volume_change": np.log(prices["Volume"]["NVDA"]).diff(),
        "spy_log_return": np.log(prices["Adj Close"]["SPY"]).diff(),
    }
).dropna()
derived.index.name = "date"
derived.round(8).to_csv("nvda_spy_daily_returns.csv", float_format="%.8f", lineterminator="\n")
```

The committed file was built from the chart endpoint's own numbers. `yfinance` rounds the adjusted close, so a rebuild through it matches the committed returns to within about 0.000001 and the gap, range and volume columns exactly, and its checksum differs. Yahoo adjusts past prices again after every new dividend or split, but each adjustment scales every earlier price by the same factor, so the returns between two days do not change.

## The forward year (`nvda_spy_daily_returns_2025.csv`)

| | |
|---|---|
| File | `data/nvda_spy_daily_returns_2025.csv`, 254 rows and the same 6 columns, 17,317 bytes, LF line endings, committed |
| What it is | The same daily ratios for the trading days from 28 January 2025 to 30 January 2026, used only by the forward test |
| Source and terms | The same Yahoo Finance chart endpoint and the same terms as the original file. Only derived ratios are committed |
| Accessed | February 2, 2026, prices up to the close of 30 January 2026 |
| SHA 256 | `766283789b14f8b94c1f968ac6b81816a541e9dbbd0584729da01d5cdf526698` |

The original file is kept unchanged, so every earlier notebook reproduces its numbers, and the new days sit in a separate file. The new fetch covered the whole span from January 2015, and on the 2,531 days the two fetches share, the returns agree to within 0.0000015. Yahoo had rescaled the adjusted prices after later dividends, which moves the last decimals. Only the rows after 27 January 2025 were kept. The first new row's return is measured from the close of 27 January 2025 in the new fetch.

The raw prices for the forward year can be fetched in the same way as for the original file, with `end='2026-01-31'` in the line above, and the same pandas code then rebuilds the file from the rows after 27 January 2025.

## The second forward year (`nvda_spy_daily_returns_2026.csv`)

| | |
|---|---|
| File | `data/nvda_spy_daily_returns_2026.csv`, 189 rows and the same 6 columns, 12,932 bytes, LF line endings, committed |
| What it is | The same daily ratios for the trading days from 2 February to 30 October 2026, used only by the second forward test |
| Source and terms | The same Yahoo Finance chart endpoint and the same terms as the original file. Only derived ratios are committed |
| Accessed | November 2, 2026, prices up to the close of 30 October 2026 |
| SHA 256 | `1144baacc67515b87ee67acf11166ab7ea0dbaa0a108d24269f4dbd6641ed02f` |

The two earlier files are kept unchanged. The new fetch again covered the whole span from January 2015, and on the days it shares with the earlier files the returns agree to within 0.0000013, for the same reason as before. Only the rows after 30 January 2026 were kept, and the first new row's return is measured from the close of 30 January 2026. The raw prices for this year can be fetched with the same line as above and `end='2026-10-31'`.

## The cash rate (`fed_funds_rate_daily.csv`)

| | |
|---|---|
| File | `data/fed_funds_rate_daily.csv`, 3,224 rows and 2 columns, 51,604 bytes, LF line endings, committed |
| What it is | The effective federal funds rate in percent a year, one row per calendar day from 1 January 2018 to 29 October 2026, used as the interest that cash earns in every trading rule |
| Source | FRED, Federal Reserve Bank of St. Louis, series `DFF` (Federal Funds Effective Rate), from the Board of Governors of the Federal Reserve System, H.15 Selected Interest Rates. The same series can be fetched without a key from `https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF` |
| Terms | Public domain on FRED, with citation requested |
| Accessed | November 2, 2026 |
| SHA 256 | `e603c55861590ef7d910357ac7fd26dbfb6f23ed6b3a6cc847e7fe19ef75f96f` |

| Column | Meaning |
|---|---|
| `date` | calendar day, weekends and holidays included, as FRED publishes the series |
| `fed_funds_rate` | the effective federal funds rate for that day, percent a year, two decimals |

Cash held from one close to the next earns the rate of the first day over the calendar days between the two closes, on a 360 day year, which is how this overnight rate accrues. Every Sharpe ratio in the notebooks is the mean of the return over that cash return divided by its standard deviation. The overnight rate is used because a rule that steps out of the stock holds cash for days or weeks, and the file starts in 2018, the year before the first day any rule is scored, and covers every day a rule holds cash up to the end of the second forward year.

## The sector funds (`sector_funds_daily_returns.csv`)

| | |
|---|---|
| File | `data/sector_funds_daily_returns.csv`, 2,974 rows and 11 columns, 373,675 bytes, LF line endings, committed |
| What it is | Daily log returns from adjusted closes, with dividends and splits, of SPY and the nine original Select Sector SPDR funds, XLB (materials), XLE (energy), XLF (financials), XLI (industrials), XLK (technology), XLP (consumer staples), XLU (utilities), XLV (health care) and XLY (consumer discretionary), on the same 2,974 trading days as the three NVDA files, from 5 January 2015 to 30 October 2026 |
| Source | The same Yahoo Finance chart endpoint as the NVDA files, `https://query1.finance.yahoo.com/v8/finance/chart/<ticker>` with dividends and splits, for prices from 2 January 2015 to 30 October 2026 |
| Terms | The same Yahoo terms as the NVDA files. Only derived log returns are committed, rounded to eight decimals |
| SHA 256 | `caa9a55c0369fe6e3236dfc179b7ba3cc2bbb78fde82560877c5d913a045e453` |

The columns are `date` and one log return column per fund, named `spy_log_return`, `xlb_log_return` and so on. The ten funds form the universe fixed in advance on which the last notebook reruns the frozen pipeline. The nine sector funds have traded since December 1998 and together hold the whole S&P 500, so the set involves no choice of stocks and no survivors. The file was built from one fetch over the whole span, so it is not split by year like the NVDA files, and its SPY column agrees with `spy_log_return` in those files to within 0.0000012, for the same reason of later dividend adjustments. The prices can be fetched again with the line used for NVDA and the tickers below, and the log difference of each adjusted close rebuilds the file.

```bash
uv run --with yfinance==0.2.52 python -c "import yfinance as yf; yf.download(['SPY', 'XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLP', 'XLU', 'XLV', 'XLY'], start='2015-01-02', end='2026-10-31', auto_adjust=False).to_csv('sector_prices.csv')"
```

## Pretrained model weights

The notebooks with pretrained models read published model weights, which are not committed. `make models` downloads each one at a fixed revision into the Hugging Face cache, and the notebook loads the weights from that cache only.

| Model | Repository | Revision | Weights | Licence |
|---|---|---|---|---|
| Chronos-Bolt tiny | `amazon/chronos-bolt-tiny` | `059e58e2d88886bc5254bceb365ffe5c71bcc261` | 34,622,352 bytes | Apache 2.0 |
| Chronos-Bolt small | `amazon/chronos-bolt-small` | `05b69b577bfe378003fc7b347058d99d2273e5f1` | 190,888,824 bytes | Apache 2.0 |
| Chronos-Bolt base | `amazon/chronos-bolt-base` | `474f187018916d39170309b3bd39bf36d39d69e0` | 821,203,576 bytes | Apache 2.0 |
| TimesFM 2.0 | `google/timesfm-2.0-500m-pytorch` | `dc2443792ce5516872b89b37cf1bc058c3bf0c10` | 1,995,406,976 bytes | Apache 2.0 |
| Chronos-2 | `amazon/chronos-2` | `e19c427c73837c00b5e932da5fbfede2929677ce` | 477,930,472 bytes | Apache 2.0 |
| TiRex | `NX-AI/TiRex`, file `model.ckpt` | `fa77b31b7813d1a1d971f6cca5f2deb024c016a7` | 141,230,262 bytes | NXAI Community License |
| TimesFM 2.5 | `google/timesfm-2.5-200m-pytorch` | `1d952420fba87f3c6dee4f240de0f1a0fbc790e3` | 925,181,104 bytes | Apache 2.0 |
| TabPFN v2 regressor | `Prior-Labs/TabPFN-v2-reg`, file `tabpfn-v2-regressor.ckpt` | `213f8e38ec399a2a385fa46cab6f22b95cd90de8` | 44,390,977 bytes | Prior Labs License 1.1 |

Each revision is the latest one published before the date the environment was pinned to when its notebook was added, 8 August 2025 for Chronos-Bolt and TimesFM 2.0, 19 September 2025 for TabPFN, 7 November 2025 for Chronos-2 and TiRex, and 19 June 2026 for TimesFM 2.5. For the Chronos and TimesFM models only `config.json` and `model.safetensors` are downloaded, for TabPFN only the regressor checkpoint and its licence, and for TiRex only the checkpoint and its licence. TiRex loads its checkpoint with PyTorch's weights only loader. Two newer models were considered and not downloaded. TimesFM 3.0 (`google/timesfm-3.0-pytorch`, August 2026) comes under the TimesFM Non-Commercial License v1.0, and TabPFN-2.5 (`Prior-Labs/tabpfn_2_5`, November 2025) under a licence that rules out commercial and production use, including model results used for commercial decisions. The TabPFN weights are not gated. The Prior Labs License is the Apache 2.0 licence with an added clause that asks for the words Built with PriorLabs-TabPFN wherever the weights, or a product that contains the weights, are distributed. This project distributes neither and states the attribution in the README. The time series models were pretrained on large public collections of time series, and nothing in this project checks whether stock prices from the test years are part of those collections.

## Columns

| Column | Meaning | Use in the notebooks |
|---|---|---|
| `date` | trading day in New York, 5 January 2015 to 27 January 2025 | the index |
| `nvda_log_return` | log of today's adjusted close over yesterday's, adjusted for splits and dividends | the series every forecast and rule is built on |
| `nvda_log_gap` | log of today's open over yesterday's close, both adjusted for splits | the overnight return, and fills at the next open |
| `nvda_log_range` | log of today's high over today's low | an input to gradient boosting and the LSTM |
| `nvda_log_volume_change` | log of today's share volume over yesterday's, adjusted for splits | relative volume, rebuilt by summing the changes |
| `spy_log_return` | log return of SPY from adjusted closes, with dividends | the market, for beta and as an input |

The log return runs from minus 0.208 to 0.261, the gap from minus 0.2145 to 0.2323, and the range from 0.0081 to 0.1658. NVDA split four for one on 20 July 2021 and ten for one on 10 June 2024. Both splits are in the adjusted prices, so neither date shows a jump in any column, and the scoring notebook checks the second one directly.

The open, high, low and close are adjusted for splits and left unadjusted for dividends, while the return uses the close adjusted for both. On the 40 days in the file when NVDA went ex dividend, the gap therefore includes the dividend, which was at most 0.46% of the previous close in 2015 and below 0.01% by 2024.

## What the data cannot show

The data holds daily prices only. It has no intraday path, no bid and ask, no order book and no record of how large a trade could have been filled at the close or the open, so every cost in the notebooks is an assumption.

Results dates, product news and the release of competing models drive the largest moves in the data, and none of those events is in the file. A model built on this file can only learn from the price's own history and the market's.

NVDA was picked for this project after its rise, which is selection on the outcome. Over the years in the file one dollar in NVDA grew to 245.1, against 3.5 in SPY. A rule that favors holding the stock looks good on this file for that reason alone. The sector funds file answers that. SPY and the nine sector funds were not chosen for how they did, and the last notebook runs the same frozen test on them.

The file ends on 27 January 2025, the day NVDA fell 0.1859 in log terms after the release of DeepSeek's R1 model a week earlier, so the last example day in the scoring notebook has no days after it.
