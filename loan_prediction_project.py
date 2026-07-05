"""
╔══════════════════════════════════════════════════════════════════╗
║        LOAN PREDICTION — DECISION TREE CLASSIFIER               ║
║        End-to-End ML Project: Preprocess → Train → Evaluate → Deploy
╚══════════════════════════════════════════════════════════════════╝

Dataset : loan_data.csv  (45,000 records)
Features: Age, Income, LoanAmount, CreditScore
Target  : Approved (0 = Rejected, 1 = Approved)
"""

# ─── Imports ─────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, roc_auc_score,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.pipeline import Pipeline
import joblib
import warnings
warnings.filterwarnings('ignore')


# ══════════════════════════════════════════════════════════════════
# STEP 1 — DATA LOADING
# ══════════════════════════════════════════════════════════════════
def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV and print a quick summary."""
    df = pd.read_csv(filepath)
    print("=" * 60)
    print("  STEP 1 — DATA LOADING")
    print("=" * 60)
    print(f"  Records  : {len(df):,}")
    print(f"  Columns  : {list(df.columns)}")
    print(f"\n  First 5 rows:\n{df.head().to_string(index=False)}")
    print(f"\n  Data types:\n{df.dtypes.to_string()}")
    print(f"\n  Missing values:\n{df.isnull().sum().to_string()}")
    return df


# ══════════════════════════════════════════════════════════════════
# STEP 2 — DATA PREPROCESSING
# ══════════════════════════════════════════════════════════════════
def preprocess(df: pd.DataFrame):
    """
    Clean data and engineer features.
    Returns: X (features DataFrame), y (target Series), feature list
    """
    print("\n" + "=" * 60)
    print("  STEP 2 — DATA PREPROCESSING")
    print("=" * 60)

    # ── 2a. Outlier removal ──────────────────────────────────────
    # Age=144 found in raw data — biologically impossible; cap at 75
    print(f"  Age max (raw)   : {df['Age'].max()}")
    print(f"  Income max (raw): {df['Income'].max():,}")

    df = df.copy()
    df['Age']    = df['Age'].clip(upper=75)
    df['Income'] = df['Income'].clip(upper=df['Income'].quantile(0.99))

    print(f"  Age max (clean) : {df['Age'].max()}")
    print(f"  Income max (clean, 99th pct): {df['Income'].max():,.0f}")

    # ── 2b. Feature engineering ──────────────────────────────────
    # Derived ratios provide the model with richer signals
    df['Debt_to_Income'] = df['LoanAmount'] / (df['Income'] + 1)
    df['Income_per_Age'] = df['Income'] / df['Age']
    print("\n  New features added: Debt_to_Income, Income_per_Age")

    # ── 2c. Class imbalance report ───────────────────────────────
    vc = df['Approved'].value_counts()
    print(f"\n  Class distribution:")
    print(f"    Rejected (0): {vc[0]:,}  ({vc[0]/len(df)*100:.1f}%)")
    print(f"    Approved (1): {vc[1]:,}  ({vc[1]/len(df)*100:.1f}%)")
    print("  → class_weight='balanced' will compensate during training.")

    features = ['Age', 'Income', 'LoanAmount', 'CreditScore',
                'Debt_to_Income', 'Income_per_Age']
    X = df[features]
    y = df['Approved']

    return X, y, features


# ══════════════════════════════════════════════════════════════════
# STEP 3 — TRAIN / TEST SPLIT
# ══════════════════════════════════════════════════════════════════
def split_data(X, y):
    """Stratified 80/20 split to preserve class ratios."""
    print("\n" + "=" * 60)
    print("  STEP 3 — TRAIN / TEST SPLIT")
    print("=" * 60)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"  Train : {len(X_train):,} records")
    print(f"  Test  : {len(X_test):,}  records")
    return X_train, X_test, y_train, y_test


# ══════════════════════════════════════════════════════════════════
# STEP 4 — MODEL TRAINING (with hyperparameter tuning)
# ══════════════════════════════════════════════════════════════════
def train_model(X_train, y_train):
    """
    Grid-search max_depth via 5-fold cross-validation (F1).
    Returns a fitted sklearn Pipeline (scaler + tree).
    """
    print("\n" + "=" * 60)
    print("  STEP 4 — MODEL TRAINING")
    print("=" * 60)

    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    depths = [3, 5, 7, 10, 15, None]
    cv_results = {}

    print("  Cross-validation (5-fold, metric=F1):")
    for d in depths:
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('clf',    DecisionTreeClassifier(
                           max_depth=d, random_state=42,
                           class_weight='balanced'))
        ])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='f1')
        cv_results[d] = scores.mean()
        print(f"    max_depth={str(d):5s}  F1={scores.mean():.4f}  ±{scores.std():.4f}")

    best_depth = max(cv_results, key=cv_results.get)
    print(f"\n  → Best max_depth: {best_depth}  (CV F1={cv_results[best_depth]:.4f})")

    # Final fit on full training set
    final_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf',    DecisionTreeClassifier(
                       max_depth=best_depth, random_state=42,
                       class_weight='balanced'))
    ])
    final_pipeline.fit(X_train, y_train)
    print("  Model trained successfully ✓")
    return final_pipeline, cv_results


# ══════════════════════════════════════════════════════════════════
# STEP 5 — EVALUATION
# ══════════════════════════════════════════════════════════════════
def evaluate(pipeline, X_test, y_test):
    """Compute and print all evaluation metrics."""
    print("\n" + "=" * 60)
    print("  STEP 5 — MODEL EVALUATION")
    print("=" * 60)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        'Accuracy' : accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall'   : recall_score(y_test, y_pred),
        'F1-Score' : f1_score(y_test, y_pred),
        'ROC-AUC'  : roc_auc_score(y_test, y_prob),
    }
    for k, v in metrics.items():
        print(f"  {k:<12}: {v:.4f}")

    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['Rejected', 'Approved'],
                                digits=4))
    return y_pred, y_prob, metrics


# ══════════════════════════════════════════════════════════════════
# STEP 6 — VISUALISATIONS
# ══════════════════════════════════════════════════════════════════
def plot_all(df_orig, features, pipeline, cv_results,
             X_test, y_test, y_pred, y_prob, metrics, out_dir='.'):
    """Generate and save all 5 figures."""
    sns.set_theme(style='whitegrid', palette='muted')
    pal = {'pos':'#4CAF50','neg':'#E53935','neu':'#1565C0','warn':'#FB8C00'}

    depths      = list(cv_results.keys())
    f1_vals     = list(cv_results.values())
    best_idx    = f1_vals.index(max(f1_vals))
    importances = pipeline.named_steps['clf'].feature_importances_
    sorted_idx  = np.argsort(importances)

    # ── Figure 1: EDA histograms ──────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Exploratory Data Analysis — Feature Distributions',
                 fontsize=17, fontweight='bold')
    colors = [pal['neu'], pal['pos'], pal['warn'],
              pal['neg'], pal['neu'], pal['pos']]
    for ax, col, c in zip(axes.flat, features, colors):
        # use engineered features from pipeline's training data where available
        if col in df_orig.columns:
            df_orig[col].hist(bins=40, ax=ax, color=c, alpha=0.82, edgecolor='white')
        ax.set_title(col, fontsize=12, fontweight='bold')
        ax.set_xlabel(col); ax.set_ylabel('Count')
    plt.tight_layout()
    fig.savefig(f'{out_dir}/fig1_eda.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── Figure 2: Correlation + target distribution ───────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Correlation Heatmap & Class Distribution',
                 fontsize=16, fontweight='bold')
    corr = df_orig[features + ['Approved']].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', ax=axes[0],
                cmap='coolwarm', linewidths=0.5, square=True, annot_kws={'size':9})
    axes[0].set_title('Feature Correlation', fontweight='bold')

    counts = df_orig['Approved'].value_counts().sort_index()
    bars = axes[1].bar(['Rejected (0)', 'Approved (1)'], counts.values,
                       color=[pal['neg'], pal['pos']], edgecolor='white', lw=1.5)
    for bar, val in zip(bars, counts.values):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+300,
                     f'{val:,}\n({val/len(df_orig)*100:.1f}%)',
                     ha='center', fontsize=11, fontweight='bold')
    axes[1].set_title('Target Distribution', fontweight='bold')
    axes[1].set_ylabel('Count')
    axes[1].set_ylim(0, max(counts.values)*1.18)
    plt.tight_layout()
    fig.savefig(f'{out_dir}/fig2_corr_target.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── Figure 3: Training — CV + Feature Importance ─────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Model Training Results', fontsize=16, fontweight='bold')

    depth_labels = [str(d) if d else 'None' for d in depths]
    bar_colors = [pal['pos'] if i == best_idx else pal['neu']
                  for i in range(len(depths))]
    bars = axes[0].bar(depth_labels, f1_vals, color=bar_colors,
                       edgecolor='white', linewidth=1.2)
    axes[0].set_xlabel('max_depth'); axes[0].set_ylabel('CV F1-Score (mean)')
    axes[0].set_title('5-Fold CV F1 by max_depth', fontweight='bold')
    axes[0].set_ylim(min(f1_vals)-0.02, max(f1_vals)+0.05)
    for bar, val in zip(bars, f1_vals):
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                     f'{val:.4f}', ha='center', fontsize=9, fontweight='bold')

    axes[1].barh([features[i] for i in sorted_idx], importances[sorted_idx],
                 color=[pal['pos'] if x > np.median(importances) else pal['neu']
                        for x in importances[sorted_idx]])
    axes[1].set_xlabel('Importance Score')
    axes[1].set_title('Feature Importance', fontweight='bold')
    for i, imp in enumerate(importances[sorted_idx]):
        axes[1].text(imp+0.001, i, f'{imp:.4f}', va='center', fontsize=9)
    plt.tight_layout()
    fig.savefig(f'{out_dir}/fig3_training.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── Figure 4: Evaluation ──────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Model Evaluation', fontsize=16, fontweight='bold')

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[0], cmap='Blues',
                linewidths=1, xticklabels=['Rejected','Approved'],
                yticklabels=['Rejected','Approved'],
                annot_kws={'size':14,'weight':'bold'})
    axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('Actual')
    axes[0].set_title('Confusion Matrix', fontweight='bold')

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[1].plot(fpr, tpr, color=pal['pos'], lw=2.5,
                 label=f"AUC = {metrics['ROC-AUC']:.4f}")
    axes[1].plot([0,1],[0,1],'--', color='grey', lw=1.5, label='Random')
    axes[1].fill_between(fpr, tpr, alpha=0.1, color=pal['pos'])
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curve', fontweight='bold'); axes[1].legend()

    m_names = list(metrics.keys())
    m_vals  = list(metrics.values())
    bar_c = [pal['pos'] if v >= 0.75 else pal['warn'] for v in m_vals]
    bars = axes[2].bar(m_names, m_vals, color=bar_c, edgecolor='white', lw=1.2)
    axes[2].set_ylim(0, 1.15); axes[2].set_ylabel('Score')
    axes[2].set_title('Evaluation Metrics', fontweight='bold')
    for bar, val in zip(bars, m_vals):
        axes[2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.012,
                     f'{val:.3f}', ha='center', fontsize=10, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{out_dir}/fig4_evaluation.png', dpi=150, bbox_inches='tight')
    plt.close()

    # ── Figure 5: Decision Tree Visual ───────────────────────
    fig, ax = plt.subplots(figsize=(22, 9))
    fig.suptitle('Decision Tree — Top 3 Levels', fontsize=16, fontweight='bold')
    plot_tree(pipeline.named_steps['clf'], max_depth=3,
              feature_names=features, class_names=['Rejected','Approved'],
              filled=True, rounded=True, fontsize=9, ax=ax,
              impurity=False, proportion=True)
    fig.savefig(f'{out_dir}/fig5_tree.png', dpi=130, bbox_inches='tight')
    plt.close()

    print(f"\n  5 figures saved to '{out_dir}/'")


# ══════════════════════════════════════════════════════════════════
# STEP 7 — DEPLOYMENT
# ══════════════════════════════════════════════════════════════════
def deploy(pipeline, model_path='loan_model.pkl'):
    """Serialize the trained pipeline for production use."""
    print("\n" + "=" * 60)
    print("  STEP 6 — DEPLOYMENT")
    print("=" * 60)
    joblib.dump(pipeline, model_path)
    print(f"  Pipeline saved → {model_path}")
    return model_path


def predict_new_applicants(model_path: str, applicants: pd.DataFrame) -> pd.DataFrame:
    """
    Load the saved model and run inference on new applicants.

    Parameters
    ----------
    model_path : str
        Path to the saved .pkl file.
    applicants : pd.DataFrame
        Must contain the 6 features used during training.

    Returns
    -------
    pd.DataFrame with columns: Decision, Confidence
    """
    pipeline  = joblib.load(model_path)
    labels    = pipeline.predict(applicants)
    probs     = pipeline.predict_proba(applicants)[:, 1]
    decisions = ['✅ APPROVED' if l == 1 else '❌ REJECTED' for l in labels]
    return pd.DataFrame({'Decision': decisions, 'Confidence': probs})


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    DATA_PATH  = 'loan_data.csv'     # ← update path if needed
    MODEL_PATH = 'loan_model.pkl'
    OUT_DIR    = '.'

    # 1. Load
    df = load_data(DATA_PATH)

    # 2. Preprocess
    X, y, features = preprocess(df)

    # 2b. Re-attach engineered features to df for plotting
    df['Debt_to_Income'] = df['LoanAmount'] / (df['Income'].clip(upper=df['Income'].quantile(0.99)) + 1)
    df['Income_per_Age'] = df['Income'].clip(upper=df['Income'].quantile(0.99)) / df['Age'].clip(upper=75)

    # 3. Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 4. Train
    pipeline, cv_results = train_model(X_train, y_train)

    # 5. Evaluate
    y_pred, y_prob, metrics = evaluate(pipeline, X_test, y_test)

    # 6. Plots
    plot_all(df, features, pipeline, cv_results,
             X_test, y_test, y_pred, y_prob, metrics, out_dir=OUT_DIR)

    # 7. Deploy
    model_path = deploy(pipeline, MODEL_PATH)

    # ── Live inference demo ──────────────────────────────────
    print("\n" + "=" * 60)
    print("  DEMO — PREDICT NEW APPLICANTS")
    print("=" * 60)

    new_applicants = pd.DataFrame({
        'Age'             : [25,    45,    30],
        'Income'          : [30000, 120000, 55000],
        'LoanAmount'      : [10000, 50000,  8000],
        'CreditScore'     : [580,   750,    620],
        'Debt_to_Income'  : [10000/30001, 50000/120001, 8000/55001],
        'Income_per_Age'  : [30000/25,    120000/45,    55000/30],
    })

    results = predict_new_applicants(model_path, new_applicants)
    for i, row in results.iterrows():
        print(f"  Applicant {i+1}: {row['Decision']}  (confidence: {row['Confidence']:.2%})")

    print("\n  Project complete! ✓")
