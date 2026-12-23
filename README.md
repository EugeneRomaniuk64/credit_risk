# Credit Risk Analysis

Predicting which loans will default, and how much money those defaults will cost.

The project compares three classification models on about 29,000 loans, measures them against the lender's own loan grade, and turns the predicted probabilities into an expected credit loss.

## Key results

Measured on 7,329 test loans that were not used for training, of which 22% defaulted:

- **Gradient Boosting (XGBoost) is the best model, with a ROC-AUC of 0.942** (95% CI 0.935–0.949). Ranking the same loans by the lender's grade alone gives 0.723.
- **Declining the riskiest 20% of loans would have avoided 82% of default losses**, compared with 50% when using the loan grade. Only 3.7% of the good loans would have been declined.
- **The default rate among the remaining loans falls from 22.0% to 6.1%.**
- **Expected loss is within 2% of the realised loss**: $7.59M predicted against $7.73M, assuming a 45% loss given default.

![Share of default losses avoided when declining the riskiest loans](results/losses_avoided.png)

## Model comparison

| | Gradient Boosting | Random Forest | Logistic Regression | Loan grade only |
|---|---|---|---|---|
| **ROC-AUC** (95% CI) | **0.942** (0.935–0.949) | 0.929 (0.920–0.937) | 0.872 (0.861–0.883) | 0.723 (0.709–0.738) |
| ROC-AUC, 5-fold CV | **0.944** | 0.929 | 0.873 | 0.726 |
| PR-AUC | **0.898** | 0.882 | 0.740 | 0.450 |
| KS statistic | **0.747** | 0.738 | 0.619 | 0.355 |
| Brier score (lower is better) | **0.055** | 0.060 | 0.100 | 0.141 |
| Precision | 0.944 | **0.949** | 0.699 | 0.620 |
| Recall | **0.739** | 0.720 | 0.674 | 0.429 |
| F1 | **0.829** | 0.819 | 0.686 | 0.507 |
| Accuracy | **0.933** | 0.930 | 0.865 | 0.817 |
| Expected / realised loss (ideal is 1) | 0.983 | 0.979 | **0.995** | 0.956 |
| Losses avoided at 20% declined | **81.7%** | 81.3% | 69.2% | 50.4% |

Accuracy needs context here: never predicting a default would already score 78.0%.

The full table is in [results/metrics.csv](results/metrics.csv).

![ROC and precision-recall curves](results/roc_pr_curves.png)

### Can the probabilities be trusted?

Expected loss is only meaningful if a predicted 20% risk really means that about 20% of such loans default. The total alone does not show this, because errors on safe and risky loans can cancel out. Logistic Regression has the closest total, yet it overestimates and underestimates risk in different ranges. Gradient Boosting follows the observed default rates most closely.

![Calibration of the three models](results/calibration.png)

## Method

**1. Exploratory analysis** ([notebook](src/exploratory_data_analysis.ipynb)): distributions, class balance, correlations, missing values, duplicates and outliers.

**2. Data cleaning** ([main.py](src/main.py)): 32,581 rows are reduced to 29,315.

| Issue | Rows | Treatment |
|---|---|---|
| Exact duplicates | 165 | Removed, so the same loan cannot be in both the training and test data |
| Age above 100 (up to 144) | 5 | Removed |
| Employed for longer than alive (123 years) | 2 | Removed |
| Missing interest rate | 3,094 | Removed |
| Missing employment length | 820 | Filled with the training median |
| Loan-to-income ratio contradicts loan amount and income | 424 in the raw data | Recalculated |

Every one of those 424 loans defaulted, so a model could have used the inconsistency itself as a signal. Recalculating the ratio prevents that.

**3. Modelling:** the data is split 75/25, stratified by default status. Imputation, scaling and encoding are fitted on the training data only. The models use mostly default settings; the Random Forest uses balanced class weights.

**4. Evaluation:** each model's classification threshold maximises F1 in 5-fold cross-validation on the training data. Confidence intervals come from 1,000 bootstrap samples of the test set. Expected loss is calculated per loan and then summed:

```
Expected Loss = PD × LGD × EAD
```

- **PD** (probability of default): predicted by the model
- **LGD** (loss given default): assumed to be 45%
- **EAD** (exposure at default): the loan amount

## Running the project

Tested with Python 3.12.

```bash
git clone https://github.com/EugeneRomaniuk64/credit_risk.git
cd credit_risk
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/main.py
```

This prints the metrics, saves the table and figures to `results/`, and opens the figures. Add `--no-show` to skip opening them, for example on a machine without a display.

## Project structure

```
credit_risk/
├── data/
│   └── credit_risk_dataset.csv
├── results/
│   ├── calibration.png
│   ├── losses_avoided.png
│   ├── metrics.csv
│   └── roc_pr_curves.png
├── src/
│   ├── exploratory_data_analysis.ipynb
│   └── main.py
├── LICENSE
├── README.md
└── requirements.txt
```

## Dataset

[Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) from Kaggle, which simulates credit bureau data. It has 32,581 loans with 11 features covering the borrower (age, income, home ownership, employment length, credit history) and the loan (purpose, grade, amount, interest rate, share of income).

## License

MIT, see [LICENSE](LICENSE).
