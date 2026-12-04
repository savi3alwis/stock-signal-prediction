# Stock Buy/Sell Signal Prediction

Machine learning models that predict whether a US stock will gain at least 10% the following year, using fundamental financial indicators.

## Problem

Investment teams screen thousands of stocks. This project asks whether fundamentals such as PE ratio, market cap, EPS, and profit margin can flag likely good (and bad) investments for the following year.

## Approach

- **Data:** 2018 financial indicators for 4,392 US-listed companies ([Kaggle](https://www.kaggle.com/datasets/cnic92/200-financial-indicators-of-us-stocks-20142018/data?select=2018_Financial_Data.csv)), with each stock's 2019 price change as the outcome
- **Target:** `Buy_Signal` = 1 if the 2019 price change is 10% or more, otherwise 0
- **Features:** 10 financial indicators plus Sector, selected from 200+ using correlation and variance inflation factors (VIF) to avoid multicollinearity
- **Preparation:** median imputation, outliers capped at the 1st and 99th percentiles, one-hot encoded Sector, 70/30 train/test split
- **Models:** logistic regression, decision tree, random forest

## Results

![Model comparison](results/model_comparison.png)

| Model | Accuracy | Recall: No Buy | Recall: Buy |
| --- | --- | --- | --- |
| Majority-class baseline (always "Buy") | 58.1% | 0% | 100% |
| Logistic Regression | 67.6% | 42% | 86% |
| **Decision Tree (selected)** | **69.4%** | **65%** | **73%** |
| Random Forest | 70.3% | 54% | 82% |

The decision tree was selected because it catches 65% of No-Buy stocks (vs. 54% for the random forest) at a cost of less than one point of accuracy, which fits the goal of avoiding bad investments. PE ratio, market cap, and EPS carry the most weight.

![Decision tree feature importance](results/decision_tree_feature_importance.png)

## Limitations

- Fundamentals only: no news or event data
- One year of data (2018 to predict 2019), which was a strong year for US equities, so results may not carry over to other markets
- Models beat the baseline by 9 to 12 points, which is a modest lift best suited to screening, not a standalone signal
- Tree depths were chosen using test accuracy, so scores are likely slightly optimistic
- Imputation, outlier caps, and feature selection used the full dataset before the train/test split

**Next steps:** train/test model across several and more recent years, include multi-class signals (Strong Buy, Strong Sell), cross-validated model selection.

## Run it

1. Download the 200+ Financial Indicators of US Stocks (2018) [data](https://www.kaggle.com/datasets/cnic92/200-financial-indicators-of-us-stocks-20142018/data?select=2018_Financial_Data.csv) (see data/2018_Financial_Data.csv). Save as:
```
data/2018_financial_data.csv
```
2. Install dependencies and open the notebook:

```
pip install -r requirements.txt
jupyter notebook stock_signal_prediction.ipynb
```

## Tech

Python, pandas, NumPy, scikit-learn, statsmodels, seaborn, matplotlib

---

Coursework project from my M.S. in Data Science (MTSU). For educational purposes only. Not financial advice.
