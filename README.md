English | [Türkçe](README.tr.md)

# Gram Gold Next-Day Price Prediction

A small linear-regression project that predicts the next trading day's closing price of gram gold in Turkish lira. The regression is written from scratch with NumPy (normal equation solved with a pseudo-inverse) and the features are standardised by hand, so no machine-learning library is involved.

## Data

`DataSet/gram_gold_10yrs.csv` is a semicolon-separated file with a date, an opening price and a closing price per day: 1,445 rows from 29 March 2021 to 27 March 2026. Dates use Turkish month names and prices use dots as thousands separators (`1.021.04`), so `Model/functions.py` converts both before the data is used.

## How it works

1. Parse the dates and prices, sort by date and fill gaps with the previous day's value.
2. The target is the next day's closing price. The features are today's opening and closing price, standardised.
3. The first 80% of the rows (in time order) train the model and the last 20% test it.
4. The last row, which has no next-day price yet, is used to make the prediction.

## Run it

```bash
pip install pandas numpy
python predict.py
```

It prints the training and test sizes, the mean squared error and R² on the test rows, and the predicted next closing price.

## Results and what to make of them

On the last 214 rows the model gets a mean squared error of about 11,254 and an R² of 0.989. That looks strong, but it comes mostly from the price level itself: gram gold rose steeply over these years, and tomorrow's close is always close to today's. A baseline that simply predicts "tomorrow's close equals today's close" scores a mean squared error of about 11,194 on the same rows, slightly better than the model. So the model has learned the level and carries no extra signal about where the price goes next, and it should not be used for trading.

## Known issues

- `sayi_duzelt` in `Model/functions.py` only returns a value when the text contains more than one dot, so prices below 1,000 TL (which have a single decimal dot) come back empty. This affects the earliest rows, from March 2021 to early June 2022, and they drop out of training. The model effectively uses 1,070 usable rows, 856 for training and 214 for testing, instead of the 1,445 in the file. Fixing the function would bring those rows back.
- The standardisation uses the mean and standard deviation of all rows, including the test rows.
- With only the opening and closing price as inputs, there is little for a regression to find beyond the current level. Lagged returns, volatility or the exchange rate would be the next things to try.

## Contact

Begüm Çetin · begumcetin22@gmail.com · [GitHub](https://github.com/beguumcetin)
