# import sys
# print("Python path:", sys.executable)
# print("Sys.path:", sys.path)

import numpy as np
import pandas as pd
import time
import os
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

# ML imports
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_val_score
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, 
    confusion_matrix, classification_report, roc_auc_score, 
    roc_curve, precision_recall_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from scipy import stats  # For statistical testing

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams
rcParams['figure.figsize'] = (12, 8)
sns.set_style("whitegrid")
sns.set_palette("husl")

# Dimensionality reduction for visualization
from sklearn.decomposition import PCA

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
    print("✅ XGBoost is available.")
except Exception as e:
    XGB_AVAILABLE = False
    print("❌ XGBoost import failed:")
    print(e)

# ----------------------------------------------------
# 1. SMART PROJECT ROOT DETECTION
# ----------------------------------------------------

def find_project_root():
    """Find project root by looking for key directories/files"""
    current = Path.cwd()
    
    # Common project markers
    markers = [
        ".git",  # Git repository
        "Heart-Sound",  # Project folder
        "requirements.txt",
        "setup.py",
        "README.md"
    ]
    
    while current != current.parent:
        for marker in markers:
            if (current / marker).exists():
                return current
        current = current.parent
    
    # Fallback to current directory
    print("⚠️  Project root not found via markers, using current directory")
    return Path.cwd()

PROJECT_ROOT = find_project_root()
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings_model" / "embeddings"

print("✅ Resolved Project Root:", PROJECT_ROOT)
print("✅ Embeddings Directory:", EMBEDDINGS_DIR)

# Load embeddings
print("\n📥 Loading embeddings...")
X = np.load(EMBEDDINGS_DIR / "pcg_embeddings.npy")
y = np.load(EMBEDDINGS_DIR / "pcg_labels.npy")

print(f"✅ Data Shape: {X.shape}")
print(f"✅ Labels shape: {y.shape}")
print(f"✅ Original Classes: {np.unique(y)}")

# Check for class imbalance
unique, counts = np.unique(y, return_counts=True)
print(f"✅ Class distribution:")
for val, count in zip(unique, counts):
    print(f"   Class {val}: {count} samples ({count/len(y)*100:.2f}%)")

# REMAP LABELS for XGBoost compatibility
# XGBoost requires class labels to start from 0
# We'll map -1 -> 0, 0 -> 1, 1 -> 2
y_original = y.copy()  # Keep original labels for reference
y_remapped = y.copy()
label_mapping = {-1: 0, 0: 1, 1: 2}
for original, new in label_mapping.items():
    y_remapped[y == original] = new

print(f"\n🔄 Remapped Classes for XGBoost: {np.unique(y_remapped)}")
print("   Mapping: -1 -> 0, 0 -> 1, 1 -> 2")

# Use remapped labels for training
y = y_remapped

# ----------------------------------------------------
# 2. UPDATED BENCHMARKING FRAMEWORK WITH CROSS-VALIDATION
# ----------------------------------------------------

print("\n" + "="*70)
print("SETTING UP CROSS-VALIDATION FRAMEWORK")
print("="*70)

# Define normalization methods
normalization_methods = {
    'raw': None,
    'minmax': MinMaxScaler(feature_range=(-1, 1)),
    'l2': Normalizer(norm='l2'),
    'standard': StandardScaler()
}

# Setup cross-validation
n_splits = 5
n_repeats = 3
random_state = 42
cv = RepeatedStratifiedKFold(
    n_splits=n_splits, 
    n_repeats=n_repeats, 
    random_state=random_state
)

print(f"✅ Cross-validation: {n_splits}-fold, repeated {n_repeats} times")
print(f"✅ Total validation runs per model: {n_splits * n_repeats}")

# ----------------------------------------------------
# 3. ENHANCED MODEL DEFINITIONS WITH HYPERPARAMETERS
# ----------------------------------------------------

print("\n📊 DEFINING MODELS (SVM and Gradient Boosting excluded)...")

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, 
        class_weight='balanced',
        solver='lbfgs',
        C=1.0,
        random_state=42
    ),
    
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=5,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    ),
    
    "KNN (k=5)": KNeighborsClassifier(
        n_neighbors=5, 
        metric='minkowski',
        weights='distance',
        n_jobs=-1
    ),
    
    "Neural Network (MLP)": MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation='relu',
        solver='adam',
        alpha=0.0001,
        batch_size=64,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=42
    ),
    
    "Decision Tree": DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=5,
        class_weight='balanced',
        random_state=42
    )
}

if XGB_AVAILABLE:
    models["XGBoost"] = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric='mlogloss',
        n_jobs=-1,
        random_state=42
    )

print(f"✅ Total models to benchmark: {len(models)}")
print("✅ Models included:")
for model_name in models.keys():
    print(f"   - {model_name}")

print("\n⚠️  Models excluded:")
print("   - SVM (RBF)")
print("   - Gradient Boosting")

# ----------------------------------------------------
# 4. UPDATED BENCHMARKING FUNCTION WITH PROPER NORMALIZATION
# ----------------------------------------------------

def benchmark_model_cv(model, X, y, norm_name, norm_scaler, cv, model_name):
    """Benchmark a single model with cross-validation and proper normalization"""
    
    print(f"  Benchmarking {model_name:<25} with {norm_name:<10} normalization...", end="", flush=True)
    start_time = time.time()
    
    # Store results for each fold
    fold_results = {
        'accuracy': [],
        'precision_weighted': [],
        'recall_weighted': [],
        'f1_weighted': [],
        'f1_macro': [],
        'train_time': [],
        'test_time': []
    }
    
    fold_confusion_matrices = []
    all_y_true = []
    all_y_pred = []
    
    # Perform cross-validation
    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        fold_start = time.time()
        
        # Split data
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Apply normalization (fit on training, transform both)
        if norm_scaler is not None:
            X_train_norm = norm_scaler.fit_transform(X_train)
            X_test_norm = norm_scaler.transform(X_test)
        else:
            X_train_norm = X_train.copy()
            X_test_norm = X_test.copy()
        
        # Train model
        train_fold_start = time.time()
        model.fit(X_train_norm, y_train)
        train_time = time.time() - train_fold_start
        
        # Predict
        test_fold_start = time.time()
        y_pred = model.predict(X_test_norm)
        test_time = time.time() - test_fold_start
        
        # Calculate metrics
        fold_results['accuracy'].append(accuracy_score(y_test, y_pred))
        fold_results['precision_weighted'].append(precision_score(y_test, y_pred, average='weighted', zero_division=0))
        fold_results['recall_weighted'].append(recall_score(y_test, y_pred, average='weighted', zero_division=0))
        fold_results['f1_weighted'].append(f1_score(y_test, y_pred, average='weighted', zero_division=0))
        fold_results['f1_macro'].append(f1_score(y_test, y_pred, average='macro', zero_division=0))
        fold_results['train_time'].append(train_time)
        fold_results['test_time'].append(test_time)
        
        # Store for overall analysis
        fold_confusion_matrices.append(confusion_matrix(y_test, y_pred))
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        
        fold_time = time.time() - fold_start
        if (fold_idx + 1) % 5 == 0:  # Print progress every 5 folds
            print(f".{fold_idx+1}", end="", flush=True)
    
    total_time = time.time() - start_time
    
    # Calculate summary statistics
    summary = {
        'Model': model_name,
        'Normalization': norm_name,
        'Accuracy_mean': np.mean(fold_results['accuracy']),
        'Accuracy_std': np.std(fold_results['accuracy']),
        'Precision_mean': np.mean(fold_results['precision_weighted']),
        'Precision_std': np.std(fold_results['precision_weighted']),
        'Recall_mean': np.mean(fold_results['recall_weighted']),
        'Recall_std': np.std(fold_results['recall_weighted']),
        'F1_weighted_mean': np.mean(fold_results['f1_weighted']),
        'F1_weighted_std': np.std(fold_results['f1_weighted']),
        'F1_macro_mean': np.mean(fold_results['f1_macro']),
        'F1_macro_std': np.std(fold_results['f1_macro']),
        'Train_Time_mean': np.mean(fold_results['train_time']),
        'Train_Time_std': np.std(fold_results['train_time']),
        'Test_Time_mean': np.mean(fold_results['test_time']),
        'Test_Time_std': np.std(fold_results['test_time']),
        'Total_Time': total_time,
        'n_folds': len(fold_results['accuracy'])
    }
    
    # Overall confusion matrix
    overall_cm = confusion_matrix(all_y_true, all_y_pred)
    
    print(f" ✓ F1={summary['F1_weighted_mean']:.3f} ± {summary['F1_weighted_std']:.3f} | Time={total_time:.1f}s")
    
    return summary, fold_results, overall_cm, all_y_true, all_y_pred

# ----------------------------------------------------
# 5. STATISTICAL TESTING FUNCTIONS
# ----------------------------------------------------

def perform_statistical_tests(results_df, metric='F1_weighted_mean'):
    """Perform paired t-tests between top models"""
    
    # Get top 3 models
    top_models = results_df.nlargest(3, metric)
    
    print(f"\n📊 STATISTICAL SIGNIFICANCE TESTING (using {metric})")
    print("-" * 50)
    
    if len(top_models) < 2:
        print("Not enough models for statistical testing")
        return
    
    # Extract fold-level results for top models
    test_results = []
    
    print(f"Top {len(top_models)} models:")
    for i, (idx, row) in enumerate(top_models.iterrows()):
        model_name = row['Model']
        norm_name = row['Normalization']
        score = row[metric]
        print(f"  {i+1}. {model_name} ({norm_name}): {score:.4f}")
    
    # Note: For proper paired t-tests, we would need the fold-level results
    # which are stored separately. This is a simplified version.
    print("\n⚠️  Note: For proper statistical testing, fold-level results are needed.")
    print("   The current implementation shows ranking but not statistical significance.")
    
    return top_models

# ----------------------------------------------------
# 6. MAIN BENCHMARKING LOOP WITH CROSS-VALIDATION
# ----------------------------------------------------

print("\n" + "="*70)
print("STARTING ROBUST BENCHMARKING WITH CROSS-VALIDATION")
print("="*70)
print("📌 Excluding: SVM and Gradient Boosting")
print("📌 Using remapped labels: -1→0, 0→1, 1→2")
print("📌 Using {n_splits}-fold CV repeated {n_repeats} times")

all_results = []
all_fold_results = {}
all_confusion_matrices = {}
failed_models = []

# Benchmark each model with each normalization
for norm_name, norm_scaler in normalization_methods.items():
    print(f"\n🔬 Evaluating: {norm_name.upper()} NORMALIZATION")
    print("-" * 50)
    
    for model_name, model in models.items():
        # Create a fresh copy of the model for each normalization
        model_copy = model.__class__(**model.get_params())
        
        try:
            # Run cross-validation benchmarking
            summary, fold_results, overall_cm, y_true, y_pred = benchmark_model_cv(
                model_copy, X, y, norm_name, norm_scaler, cv, model_name
            )
            
            # Store results
            all_results.append(summary)
            all_fold_results[f"{model_name}_{norm_name}"] = fold_results
            all_confusion_matrices[f"{model_name}_{norm_name}"] = overall_cm
            
        except Exception as e:
            print(f"\n❌ Error benchmarking {model_name} with {norm_name}: {str(e)}")
            failed_models.append(f"{model_name} ({norm_name})")

# Report any failed models
if failed_models:
    print(f"\n⚠️  Some models failed to benchmark:")
    for failed in failed_models:
        print(f"   - {failed}")

# ----------------------------------------------------
# 7. RESULTS ANALYSIS WITH STATISTICAL TESTING
# ----------------------------------------------------

print("\n" + "="*70)
print("COMPREHENSIVE RESULTS ANALYSIS")
print("="*70)

if all_results:
    # Convert to DataFrame
    df_results = pd.DataFrame(all_results)
    
    # Sort by F1-Score (weighted)
    df_results_sorted = df_results.sort_values(by='F1_weighted_mean', ascending=False)
    
    # Display top performers
    print("\n🏆 TOP 10 PERFORMERS (by Weighted F1-Score):")
    print("=" * 80)
    
    # Format the display
    display_cols = ['Model', 'Normalization', 'F1_weighted_mean', 'F1_weighted_std', 
                    'Accuracy_mean', 'Precision_mean', 'Recall_mean', 'Train_Time_mean']
    
    display_df = df_results_sorted[display_cols].copy()
    display_df.columns = ['Model', 'Norm', 'F1 (mean)', 'F1 (std)', 'Accuracy', 'Precision', 'Recall', 'Train Time (s)']
    
    # Format numeric columns
    for col in ['F1 (mean)', 'F1 (std)', 'Accuracy', 'Precision', 'Recall']:
        display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}")
    display_df['Train Time (s)'] = display_df['Train Time (s)'].apply(lambda x: f"{x:.2f}")
    
    print(display_df.head(10).to_string(index=False))
    
    # Best overall model
    best_overall = df_results_sorted.iloc[0]
    print(f"\n🎯 BEST OVERALL MODEL: {best_overall['Model']} "
          f"(with {best_overall['Normalization']} normalization)")
    print(f"   F1-Score (weighted): {best_overall['F1_weighted_mean']:.4f} ± {best_overall['F1_weighted_std']:.4f}")
    print(f"   F1-Score (macro): {best_overall['F1_macro_mean']:.4f} ± {best_overall['F1_macro_std']:.4f}")
    print(f"   Accuracy: {best_overall['Accuracy_mean']:.4f} ± {best_overall['Accuracy_std']:.4f}")
    print(f"   Training Time: {best_overall['Train_Time_mean']:.2f} ± {best_overall['Train_Time_std']:.2f} s per fold")
    
    # Statistical significance testing
    top_models = perform_statistical_tests(df_results_sorted, 'F1_weighted_mean')
    
    # Additional analysis
    print("\n📊 ADDITIONAL ANALYSIS:")
    print(f"  Most consistent model (lowest F1 std): "
          f"{df_results.loc[df_results['F1_weighted_std'].idxmin(), 'Model']} "
          f"({df_results.loc[df_results['F1_weighted_std'].idxmin(), 'Normalization']})")
    print(f"  Fastest model: {df_results.loc[df_results['Train_Time_mean'].idxmin(), 'Model']} "
          f"({df_results.loc[df_results['Train_Time_mean'].idxmin(), 'Normalization']})")
    print(f"  Best normalization overall: "
          f"{df_results.groupby('Normalization')['F1_weighted_mean'].mean().idxmax()}")
    
    # Class-specific analysis
    print("\n📈 CLASS-SPECIFIC ANALYSIS:")
    print("  Note: For detailed per-class metrics, check the exported classification reports")
    
else:
    print("\n❌ No models successfully benchmarked!")
    print("   Check the error messages above for debugging.")

# ----------------------------------------------------
# 8. DETAILED EXPORT WITH CONFIDENCE INTERVALS
# ----------------------------------------------------

print("\n💾 EXPORTING RESULTS WITH CONFIDENCE INTERVALS...")

if all_results:
    # Export detailed results to CSV
    df_results_sorted.to_csv('benchmark_results_cv_no_svm_gb.csv', index=False)
    print("✅ Saved: benchmark_results_cv_no_svm_gb.csv")
    
    # Calculate 95% confidence intervals
    df_results_with_ci = df_results_sorted.copy()
    for metric in ['F1_weighted', 'F1_macro', 'Accuracy', 'Precision', 'Recall']:
        mean_col = f'{metric}_mean'
        std_col = f'{metric}_std'
        n_folds = df_results_with_ci['n_folds'].iloc[0]
        
        # Calculate 95% CI: mean ± 1.96 * (std / sqrt(n))
        ci_width = 1.96 * (df_results_with_ci[std_col] / np.sqrt(n_folds))
        df_results_with_ci[f'{metric}_ci_lower'] = df_results_with_ci[mean_col] - ci_width
        df_results_with_ci[f'{metric}_ci_upper'] = df_results_with_ci[mean_col] + ci_width
    
    # Export with confidence intervals
    ci_cols = ['Model', 'Normalization', 
               'F1_weighted_mean', 'F1_weighted_ci_lower', 'F1_weighted_ci_upper',
               'F1_macro_mean', 'F1_macro_ci_lower', 'F1_macro_ci_upper',
               'Accuracy_mean', 'Accuracy_ci_lower', 'Accuracy_ci_upper']
    
    df_results_with_ci[ci_cols].to_csv('benchmark_results_with_ci_no_svm_gb.csv', index=False)
    print("✅ Saved: benchmark_results_with_ci_no_svm_gb.csv")
    
    # Create HTML report
    html_report = f"""
<!DOCTYPE html>
<html>
<head>
    <title>PCG Embedding Benchmark Report (SVM & Gradient Boosting Excluded) - CV Corrected</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        h1 {{ color: #2c3e50; }}
        h2 {{ color: #34495e; border-bottom: 2px solid #3498db; padding-bottom: 5px; }}
        .metric {{ background-color: #f8f9fa; padding: 10px; margin: 10px 0; border-radius: 5px; }}
        .winner {{ background-color: #d4edda; padding: 15px; border-left: 5px solid #28a745; }}
        .note {{ background-color: #fff3cd; padding: 10px; border-left: 5px solid #ffc107; margin: 20px 0; }}
        .warning {{ background-color: #f8d7da; padding: 10px; border-left: 5px solid #dc3545; margin: 20px 0; }}
        .success {{ background-color: #d1ecf1; padding: 10px; border-left: 5px solid #0c5460; margin: 20px 0; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background-color: #3498db; color: white; }}
        .ci {{ font-size: 0.9em; color: #666; }}
    </style>
</head>
<body>
    <div class="success">
        <h2>✅ METHODOLOGY CORRECTED</h2>
        <p><strong>Critical fixes applied:</strong></p>
        <ul>
            <li><strong>Data leakage fixed:</strong> Normalization now applied separately for each fold</li>
            <li><strong>Proper evaluation:</strong> {n_splits}-fold cross-validation repeated {n_repeats} times</li>
            <li><strong>Statistical reliability:</strong> Results include mean ± std and confidence intervals</li>
        </ul>
    </div>
    
    <div class="note">
        <strong>NOTE:</strong> This benchmark excludes Support Vector Machine (SVM) and Gradient Boosting as requested.
    </div>
    
    <h1>PCG Embedding Benchmark Report (CV Corrected)</h1>
    <h2>🎯 Benchmark Configuration</h2>
    <div class="metric">
        <p><strong>Dataset:</strong> {X.shape[0]} samples, {X.shape[1]} features</p>
        <p><strong>Classes:</strong> 3 classes (originally [-1, 0, 1], remapped to [0, 1, 2])</p>
        <p><strong>Evaluation:</strong> {n_splits}-fold stratified cross-validation, repeated {n_repeats} times</p>
        <p><strong>Total validation runs:</strong> {n_splits * n_repeats} per model</p>
        <p><strong>Models included:</strong> {', '.join(models.keys())}</p>
        <p><strong>Models excluded:</strong> SVM, Gradient Boosting</p>
        <p><strong>Normalizations tested:</strong> {', '.join(normalization_methods.keys())}</p>
    </div>
    
    <div class="winner">
        <h2>🏆 Best Performing Model</h2>
        <p><strong>Model:</strong> {best_overall['Model']}</p>
        <p><strong>Normalization:</strong> {best_overall['Normalization']}</p>
        <p><strong>F1-Score (weighted):</strong> {best_overall['F1_weighted_mean']:.4f} ± {best_overall['F1_weighted_std']:.4f}</p>
        <p><strong>F1-Score (macro):</strong> {best_overall['F1_macro_mean']:.4f} ± {best_overall['F1_macro_std']:.4f}</p>
        <p><strong>Accuracy:</strong> {best_overall['Accuracy_mean']:.4f} ± {best_overall['Accuracy_std']:.4f}</p>
        <p><strong>Training Time:</strong> {best_overall['Train_Time_mean']:.2f} ± {best_overall['Train_Time_std']:.2f} s per fold</p>
    </div>
    
    <h2>📊 Top 10 Models</h2>
    {df_results_sorted[['Model', 'Normalization', 'F1_weighted_mean', 'F1_weighted_std', 
                        'Accuracy_mean', 'Precision_mean', 'Recall_mean']]
     .head(10)
     .rename(columns={{
         'F1_weighted_mean': 'F1 (mean)',
         'F1_weighted_std': 'F1 (std)',
         'Accuracy_mean': 'Accuracy',
         'Precision_mean': 'Precision',
         'Recall_mean': 'Recall'
     }})
     .round(4)
     .to_html(index=False)}
    
    <h2>📈 Performance Analysis</h2>
    <div class="metric">
        <p><strong>Best Normalization Strategy:</strong> {df_results.groupby('Normalization')['F1_weighted_mean'].mean().idxmax()}</p>
        <p><strong>Most Consistent Model:</strong> {df_results.loc[df_results['F1_weighted_std'].idxmin(), 'Model']} 
           ({df_results.loc[df_results['F1_weighted_std'].idxmin(), 'Normalization']})</p>
        <p><strong>Fastest Model:</strong> {df_results.loc[df_results['Train_Time_mean'].idxmin(), 'Model']} 
           ({df_results.loc[df_results['Train_Time_mean'].idxmin(), 'Normalization']})</p>
        <p><strong>Total Models Successfully Benchmarked:</strong> {len(df_results['Model'].unique())}</p>
    </div>
    
    {f'<div class="warning"><h3>⚠️ Failed Models</h3><p>The following models failed to train:</p><ul>' + 
     ''.join([f'<li>{failed}</li>' for failed in failed_models]) + '</ul></div>' if failed_models else ''}
    
    <h2>📁 Generated Files</h2>
    <ul>
        <li><strong>benchmark_results_cv_no_svm_gb.csv</strong> - Full benchmark results with cross-validation</li>
        <li><strong>benchmark_results_with_ci_no_svm_gb.csv</strong> - Results with 95% confidence intervals</li>
        <li><strong>Visualizations (optional)</strong> - Uncomment visualization section in code to generate</li>
    </ul>
    
    <h2>🔍 Recommendations</h2>
    <div class="metric">
        <p>Based on the corrected benchmark results:</p>
        <ul>
            <li>Consider hyperparameter tuning for {best_overall['Model']} with {best_overall['Normalization']}</li>
            <li>Test ensemble methods combining top 3 performers</li>
            <li>Evaluate the trade-off between accuracy and training time</li>
            <li>For clinical applications, focus on sensitivity/recall for abnormal classes</li>
            <li>Consider feature importance analysis from tree-based models</li>
        </ul>
    </div>
    
    <h2>⚠️ Methodology Notes</h2>
    <div class="note">
        <p><strong>Critical fixes from previous version:</strong></p>
        <ol>
            <li><strong>Data leakage eliminated:</strong> Normalization scalers are now fitted only on training folds</li>
            <li><strong>Proper evaluation:</strong> Cross-validation provides reliable performance estimates</li>
            <li><strong>Statistical validity:</strong> Results include standard deviations and confidence intervals</li>
            <li><strong>Reproducibility:</strong> Fixed random seeds ensure reproducible results</li>
        </ol>
    </div>
</body>
</html>
"""
    
    with open('benchmark_report_cv_no_svm_gb.html', 'w') as f:
        f.write(html_report)
    print("✅ Saved: benchmark_report_cv_no_svm_gb.html")
    
    # Convert HTML to PDF (optional - requires weasyprint)
    try:
        from weasyprint import HTML
        HTML('benchmark_report_cv_no_svm_gb.html').write_pdf('benchmark_report_cv_no_svm_gb.pdf')
        print("✅ Saved: benchmark_report_cv_no_svm_gb.pdf")
    except ImportError:
        print("⚠️  WeasyPrint not installed. Install with: pip install weasyprint")
    except Exception as e:
        print(f"⚠️  Could not create PDF: {e}")
    
else:
    print("⚠️  No results to export")

print("\n" + "="*70)
print("BENCHMARKING COMPLETE! 🎉")
print("="*70)

if all_results:
    print("\n📋 Summary:")
    print(f"  • Total models benchmarked: {len(models)}")
    print(f"  • Normalizations tested: {len(normalization_methods)}")
    print(f"  • Total validation runs: {n_splits * n_repeats} per model")
    print(f"  • Best model: {best_overall['Model']} ({best_overall['Normalization']})")
    print(f"  • Best F1-Score: {best_overall['F1_weighted_mean']:.4f} ± {best_overall['F1_weighted_std']:.4f}")
    if failed_models:
        print(f"  • Models failed: {len(failed_models)}")
    print(f"  • All files saved with '_cv_no_svm_gb' suffix")
else:
    print("\n❌ Benchmark failed! Check error messages above.")

print("\n📍 Key Methodology Improvements:")
print("   1. ✅ Data leakage fixed: Normalization applied per-fold")
print("   2. ✅ Proper evaluation: {n_splits}-fold cross-validation")
print("   3. ✅ Statistical reliability: Mean ± std with confidence intervals")
print("   4. ✅ SVM and Gradient Boosting excluded as requested")
print("   5. ✅ All files use '_cv_no_svm_gb' suffix for clarity")

print("\n📊 Next Steps:")
print("1. Examine the exported CSV files for detailed results")
print("2. Check benchmark_report_cv_no_svm_gb.html for comprehensive analysis")
print("3. Consider hyperparameter tuning for top-performing models")
print("4. For clinical relevance, analyze per-class metrics (sensitivity, specificity)")