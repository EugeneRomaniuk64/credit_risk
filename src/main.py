"""Predict loan defaults, compare models and estimate expected credit loss.

Usage: python src/main.py [--no-show]
Writes the metrics table and the figures to results/.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patheffects import withStroke
from matplotlib.ticker import PercentFormatter
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / 'data' / 'credit_risk_dataset.csv'
RESULTS_DIR = ROOT / 'results'

SEED = 123
LGD = 0.45  # Loss given default
MAX_AGE = 100  # Ages above this are data entry errors (the raw data goes up to 144)
DECLINE_RATE = 0.20  # Share of the riskiest loans declined in the portfolio comparison
N_BOOTSTRAP = 1000

TARGET = 'loan_status'
NUMERIC = [
    'person_age', 'person_income', 'person_emp_length', 'loan_amnt',
    'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length',
]
CATEGORICAL = [
    'person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file',
]
LENDER_FEATURES = ['loan_grade', 'loan_int_rate']  # Already contain the lender's own view of the risk

BENCHMARK = 'Loan grade only (benchmark)'
NO_LENDER = 'Gradient Boosting (no grade/rate)'

COLORS = {
    'Gradient Boosting': '#257de0',
    'Random Forest': '#f47230',
    'Logistic Regression': '#00b894',
    BENCHMARK: '#666666',
}
INK, MUTED, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'


# DATA CLEANING

def clean_data(df):
    """Remove invalid rows and return the clean data with a log of rows removed per step.

    Missing employment lengths are kept: they are imputed inside the model pipelines,
    so that the median is learned from the training data only.
    """
    removed = {}

    def keep(data, mask, step):
        removed[step] = int((~mask).sum())
        return data[mask]

    df = keep(df, ~df.duplicated(), 'Exact duplicates')
    df = keep(df, df['person_age'] <= MAX_AGE, f'Age above {MAX_AGE}')
    df = keep(df, ~(df['person_emp_length'] >= df['person_age']), 'Employed for longer than alive')
    df = keep(df, df['loan_int_rate'].notna(), 'Missing interest rate')

    # In ~1% of rows this column contradicts loan amount / income, and all of those loans defaulted.
    # Recomputing it stops the models from using the inconsistency as a signal.
    df = df.assign(loan_percent_income=df['loan_amnt'] / df['person_income'])

    return df.reset_index(drop=True), removed


# MODELS

def preprocessor(exclude=(), only=None, scale=False):
    """Impute (and optionally scale) numeric columns, one-hot encode categorical ones."""
    used = [c for c in (only or NUMERIC + CATEGORICAL) if c not in exclude]
    impute = SimpleImputer(strategy='median')
    return ColumnTransformer([
        ('num', make_pipeline(impute, StandardScaler()) if scale else impute,
         [c for c in NUMERIC if c in used]),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
         [c for c in CATEGORICAL if c in used]),
    ])


def build_models():
    return {
        'Gradient Boosting': make_pipeline(preprocessor(), XGBClassifier(random_state=SEED)),
        'Random Forest': make_pipeline(
            preprocessor(),
            RandomForestClassifier(random_state=SEED, class_weight='balanced', n_jobs=-1),
        ),
        'Logistic Regression': make_pipeline(preprocessor(scale=True), LogisticRegression(max_iter=1000)),
        # How well does the lender's existing grade already do on its own?
        BENCHMARK: make_pipeline(preprocessor(only=['loan_grade']), LogisticRegression()),
        # How much of the performance survives without the lender's own assessment?
        NO_LENDER: make_pipeline(preprocessor(exclude=LENDER_FEATURES), XGBClassifier(random_state=SEED)),
    }


# EVALUATION

def cross_validate_model(model, X_train, y_train):
    """Return the AUC of each fold and the F1-optimal threshold, using training data only."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof_probs = cross_val_predict(model, X_train, y_train, cv=cv, method='predict_proba')[:, 1]

    fold_aucs = [
        roc_auc_score(y_train.iloc[fold], oof_probs[fold]) for _, fold in cv.split(X_train, y_train)
    ]
    thresholds = np.linspace(0, 1, 101)
    scores = [f1_score(y_train, oof_probs >= t, zero_division=0) for t in thresholds]

    return np.array(fold_aucs), thresholds[np.argmax(scores)]


def cumulative_share(y_prob, amounts):
    """Share of `amounts` captured when declining loans from the riskiest to the safest.

    Loans with the same score are treated as one block, so ties do not depend on row order.
    """
    order = np.argsort(-y_prob, kind='stable')
    last_of_block = np.append(np.diff(y_prob[order]) != 0, True)
    declined = (np.flatnonzero(last_of_block) + 1) / len(y_prob)
    captured = np.cumsum(amounts[order])[last_of_block] / amounts.sum()
    return np.insert(declined, 0, 0), np.insert(captured, 0, 0)


def share_at(y_prob, amounts, decline_rate=DECLINE_RATE):
    return np.interp(decline_rate, *cumulative_share(y_prob, amounts))


def bootstrap_ci(metric, *arrays):
    """95% confidence interval of a metric over resampled test sets."""
    rng = np.random.default_rng(SEED)
    n = len(arrays[0])
    values = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        values.append(metric(*(a[idx] for a in arrays)))
    return np.percentile(values, [2.5, 97.5])


def evaluate_model(y_prob, y_test, threshold, ead):
    y_pred = (y_prob >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    expected_loss = np.sum(y_prob * LGD * ead)
    realised = y_test * LGD * ead
    auc_low, auc_high = bootstrap_ci(roc_auc_score, y_test, y_prob)
    avoided_low, avoided_high = bootstrap_ci(share_at, y_prob, realised)
    defaults_declined = share_at(y_prob, y_test)

    return {
        # Ranking: does the model give riskier loans a higher PD?
        'ROC-AUC': roc_auc_score(y_test, y_prob),
        'ROC-AUC low': auc_low,
        'ROC-AUC high': auc_high,
        'PR-AUC': average_precision_score(y_test, y_prob),
        'KS': np.max(tpr - fpr),
        # Classification at the chosen threshold
        'Threshold': threshold,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1': f1_score(y_test, y_pred),
        # Probability quality: can the PD be used in the expected loss formula?
        'Brier score': brier_score_loss(y_test, y_prob),
        'Expected loss': expected_loss,
        'Expected / realised loss': expected_loss / realised.sum(),
        # Portfolio effect of declining the riskiest loans
        'Losses avoided': share_at(y_prob, realised),
        'Losses avoided low': avoided_low,
        'Losses avoided high': avoided_high,
        'Good loans declined': share_at(y_prob, 1 - y_test),
        'Default rate of approved': y_test.mean() * (1 - defaults_declined) / (1 - DECLINE_RATE),
    }


# FIGURES

def style_axis(ax, title, xlabel, ylabel):
    ax.set_title(title, loc='left', color=INK, fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, pad=6)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(AXIS)


def plot_discrimination(probs, y_test):
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5.5))

    for name, color in COLORS.items():
        fpr, tpr, _ = roc_curve(y_test, probs[name])
        precision, recall, _ = precision_recall_curve(y_test, probs[name])
        auc, ap = roc_auc_score(y_test, probs[name]), average_precision_score(y_test, probs[name])
        ax_roc.plot(fpr, tpr, color=color, linewidth=2, label=f'{name}: {auc:.3f}')
        # Drop the artificial (recall 0, precision 1) end point
        ax_pr.plot(recall[:-1], precision[:-1], color=color, linewidth=2, label=f'{name}: {ap:.3f}')

    ax_roc.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, dashes=(4, 3), label='Random: 0.500')
    base = y_test.mean()
    ax_pr.axhline(base, color=MUTED, linewidth=1.5, dashes=(4, 3), label=f'Random: {base:.3f}')

    style_axis(ax_roc, 'ROC curve', 'False positive rate', 'True positive rate')
    style_axis(ax_pr, 'Precision-recall curve', 'Recall', 'Precision')
    ax_roc.legend(title='ROC-AUC', loc='lower right', frameon=False, labelcolor=INK, alignment='left')
    ax_pr.legend(title='PR-AUC', loc='lower left', bbox_to_anchor=(0, 0.23), frameon=False,
                 labelcolor=INK, alignment='left')
    fig.tight_layout(w_pad=3)
    return fig


def plot_calibration(probs, y_test):
    names = [name for name in COLORS if name != BENCHMARK]
    fig, axes = plt.subplots(1, len(names), figsize=(13, 4.8))

    for ax, name in zip(axes, names):
        observed, predicted = calibration_curve(y_test, probs[name], n_bins=10, strategy='quantile')
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, dashes=(4, 3))
        ax.plot(predicted, observed, color=COLORS[name], linewidth=2, marker='o', markersize=8,
                markeredgecolor='white', markeredgewidth=1.5, clip_on=False)
        ax.annotate('Perfect calibration', (0.52, 0.47), color=MUTED, fontsize=9)
        style_axis(ax, name, 'Predicted probability of default', 'Observed default rate')
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))

    fig.tight_layout(w_pad=2)
    return fig


def plot_losses_avoided(probs, realised_loss):
    fig, ax = plt.subplots(figsize=(9, 5.8))

    best = max(COLORS, key=lambda name: share_at(probs[name], realised_loss))
    for name, color in COLORS.items():
        on_top = name == best
        ax.plot(*cumulative_share(probs[name], realised_loss), color=color, linewidth=2, label=name)
        avoided = share_at(probs[name], realised_loss)
        ax.plot(DECLINE_RATE, avoided, 'o', color=color, markersize=9,
                markeredgecolor='white', markeredgewidth=1.5, zorder=4 if on_top else 3)
        # The best model is labelled above its curve, so close results do not overlap
        ax.annotate(f'{avoided:.0%}', (DECLINE_RATE, avoided), xytext=(-9, 7) if on_top else (9, -13),
                    ha='right' if on_top else 'left',
                    textcoords='offset points', color=INK, fontsize=10, fontweight='bold',
                    path_effects=[withStroke(linewidth=3, foreground='white')])

    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, dashes=(4, 3), label='Declining at random')
    ax.axvline(DECLINE_RATE, color=AXIS, linewidth=1, zorder=0)

    style_axis(ax, 'Default losses avoided by declining the riskiest loans',
               'Share of loans declined, riskiest first', 'Share of default losses avoided')
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc='lower right', frameon=False, labelcolor=INK)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--no-show', action='store_true', help='save the figures without opening windows')
    args = parser.parse_args()
    matplotlib.use('Agg' if args.no_show else 'TkAgg')

    raw = pd.read_csv(DATA_PATH)
    df, removed = clean_data(raw)

    print(f'Rows loaded: {len(raw):,}')
    for step, count in removed.items():
        print(f'  - {step}: {count:,}')
    print(f'Rows after cleaning: {len(df):,}\n')

    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    y_test, ead = y_test.to_numpy(), X_test['loan_amnt'].to_numpy()
    realised_loss = y_test * LGD * ead

    results, probs = {}, {}
    for name, model in build_models().items():
        fold_aucs, threshold = cross_validate_model(model, X_train, y_train)
        model.fit(X_train, y_train)
        probs[name] = model.predict_proba(X_test)[:, 1].astype(float)
        results[name] = {
            'CV ROC-AUC': fold_aucs.mean(),
            'CV ROC-AUC std': fold_aucs.std(),
            **evaluate_model(probs[name], y_test, threshold, ead),
        }
    results_df = pd.DataFrame(results)

    print(f'Loans tested: {len(y_test):,} (total amount ${ead.sum():,.0f})')
    print(f'Default rate: {y_test.mean():.1%} (accuracy of never predicting a default: {1 - y_test.mean():.1%})')
    print(f'Realised loss at {LGD:.0%} LGD: ${realised_loss.sum():,.0f}')
    print(f'Portfolio metrics assume the riskiest {DECLINE_RATE:.0%} of loans are declined\n')
    for name, metrics in results_df.items():
        print(name)
        for metric, value in metrics.items():
            print(f'  {metric:<26}' + (f'${value:,.0f}' if metric == 'Expected loss' else f'{value:.3f}'))

    RESULTS_DIR.mkdir(exist_ok=True)
    results_df.T.round(4).to_csv(RESULTS_DIR / 'metrics.csv', index_label='Model')
    figures = {
        'roc_pr_curves.png': plot_discrimination(probs, y_test),
        'calibration.png': plot_calibration(probs, y_test),
        'losses_avoided.png': plot_losses_avoided(probs, realised_loss),
    }
    for filename, fig in figures.items():
        fig.savefig(RESULTS_DIR / filename, dpi=150, facecolor='white')
    print(f'\nSaved metrics and figures to {RESULTS_DIR}')

    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
