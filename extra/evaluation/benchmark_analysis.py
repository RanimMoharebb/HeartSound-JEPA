import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Load the data
df_ci = pd.read_csv('benchmark_results_with_ci_no_svm_gb.csv')
df_cv = pd.read_csv('benchmark_results_cv_no_svm_gb.csv')

# Merge the dataframes
df_merged = pd.merge(df_ci, df_cv, on=['Model', 'Normalization'], suffixes=('_ci', '_cv'))

# Debug: Print column names to see what we have
print("Columns in merged DataFrame:")
for col in df_merged.columns:
    print(f"  - {col}")

# Create a combined identifier
df_merged['Model_Norm'] = df_merged['Model'] + ' (' + df_merged['Normalization'] + ')'

# 1. BASIC SUMMARY STATISTICS
print("\n" + "=" * 80)
print("BENCHMARK ANALYSIS REPORT")
print("=" * 80)

print("\n1. TOP 10 MODELS BY F1 WEIGHTED SCORE:")
print("-" * 60)
top_f1 = df_merged.sort_values('F1_weighted_mean_ci', ascending=False).head(10)
print(top_f1[['Model', 'Normalization', 'F1_weighted_mean_ci', 
              'F1_weighted_ci_lower', 'F1_weighted_ci_upper',
              'Accuracy_mean_ci', 'Train_Time_mean']].to_string())

print("\n2. TOP 10 MODELS BY ACCURACY:")
print("-" * 60)
top_acc = df_merged.sort_values('Accuracy_mean_ci', ascending=False).head(10)
print(top_acc[['Model', 'Normalization', 'Accuracy_mean_ci',
               'Accuracy_ci_lower', 'Accuracy_ci_upper',
               'F1_weighted_mean_ci', 'Train_Time_mean']].to_string())

print("\n3. TOP 10 MODELS BY F1 MACRO SCORE (CLASS BALANCE):")
print("-" * 60)
top_macro = df_merged.sort_values('F1_macro_mean_ci', ascending=False).head(10)
print(top_macro[['Model', 'Normalization', 'F1_macro_mean_ci',
                 'F1_macro_ci_lower', 'F1_macro_ci_upper',
                 'F1_weighted_mean_ci', 'Train_Time_mean']].to_string())

# 2. STATISTICAL SIGNIFICANCE ANALYSIS
def check_significant_overlap(row1, row2, metric='F1_weighted'):
    """Check if confidence intervals significantly overlap"""
    ci1_lower = row1[f'{metric}_ci_lower']
    ci1_upper = row1[f'{metric}_ci_upper']
    ci2_lower = row2[f'{metric}_ci_lower']
    ci2_upper = row2[f'{metric}_ci_upper']
    
    # Check for overlap
    overlap = max(0, min(ci1_upper, ci2_upper) - max(ci1_lower, ci2_lower))
    
    # Calculate if one is clearly better (no overlap or minimal overlap)
    no_overlap = (ci1_upper < ci2_lower) or (ci2_upper < ci1_lower)
    
    return not no_overlap, overlap

# Compare top model with others
print("\n4. STATISTICAL SIGNIFICANCE ANALYSIS (vs Top Model):")
print("-" * 60)
top_model = df_merged.loc[df_merged['F1_weighted_mean_ci'].idxmax()]
print(f"Reference Model: {top_model['Model']} ({top_model['Normalization']})")
print(f"Reference F1: {top_model['F1_weighted_mean_ci']:.4f}")
print(f"Reference CI: [{top_model['F1_weighted_ci_lower']:.4f}, {top_model['F1_weighted_ci_upper']:.4f}]")

for i, row in df_merged.nlargest(6, 'F1_weighted_mean_ci')[1:].iterrows():
    overlap, overlap_value = check_significant_overlap(top_model, row)
    if overlap:
        print(f"{row['Model']} ({row['Normalization']}): NOT significantly different (CI overlap)")
    else:
        print(f"{row['Model']} ({row['Normalization']}): SIGNIFICANTLY WORSE")

# 3. EFFICIENCY ANALYSIS (Performance vs Time Trade-off)
print("\n5. EFFICIENCY ANALYSIS (Performance per Training Second):")
print("-" * 60)
df_merged['F1_per_second'] = df_merged['F1_weighted_mean_ci'] / df_merged['Train_Time_mean']
df_merged['Accuracy_per_second'] = df_merged['Accuracy_mean_ci'] / df_merged['Train_Time_mean']

top_efficient = df_merged.sort_values('F1_per_second', ascending=False).head(5)
print("Most efficient models (F1 per training second):")
print(top_efficient[['Model', 'Normalization', 'F1_weighted_mean_ci', 
                     'Train_Time_mean', 'F1_per_second']].to_string())

# 4. STABILITY ANALYSIS (Confidence Interval Width)
print("\n6. STABILITY ANALYSIS (Narrower CI = More Stable):")
print("-" * 60)
df_merged['F1_CI_width'] = df_merged['F1_weighted_ci_upper'] - df_merged['F1_weighted_ci_lower']
df_merged['Accuracy_CI_width'] = df_merged['Accuracy_ci_upper'] - df_merged['Accuracy_ci_lower']

top_stable = df_merged.sort_values('F1_CI_width').head(5)
print("Most stable models (narrowest confidence intervals):")
print(top_stable[['Model', 'Normalization', 'F1_weighted_mean_ci', 
                  'F1_CI_width', 'F1_weighted_ci_lower', 'F1_weighted_ci_upper']].to_string())

# 5. RECOMMENDATION ENGINE
print("\n7. FINAL RECOMMENDATIONS:")
print("-" * 60)

# Criteria weights (adjust based on priority)
weights = {
    'F1_weighted': 0.4,
    'Accuracy': 0.3,
    'Training_Time': 0.1,
    'Stability': 0.2
}

# Normalize scores
metrics_to_normalize = {
    'F1_weighted_mean_ci': False,  # Higher is better
    'Accuracy_mean_ci': False,     # Higher is better
    'Train_Time_mean': True,       # Lower is better
    'F1_CI_width': True           # Lower is better
}

for metric, invert in metrics_to_normalize.items():
    min_val = df_merged[metric].min()
    max_val = df_merged[metric].max()
    
    if invert:
        # Lower is better - invert the normalization
        df_merged[f'{metric}_norm'] = 1 - ((df_merged[metric] - min_val) / 
                                          (max_val - min_val + 1e-10))
    else:
        # Higher is better - regular normalization
        df_merged[f'{metric}_norm'] = (df_merged[metric] - min_val) / \
                                     (max_val - min_val + 1e-10)

# Calculate composite score
df_merged['Composite_Score'] = (
    weights['F1_weighted'] * df_merged['F1_weighted_mean_ci_norm'] +
    weights['Accuracy'] * df_merged['Accuracy_mean_ci_norm'] +
    weights['Training_Time'] * df_merged['Train_Time_mean_norm'] +
    weights['Stability'] * df_merged['F1_CI_width_norm']
)

# Get recommendations for different scenarios
print("\nA. BEST OVERALL PERFORMER:")
best_overall = df_merged.loc[df_merged['Composite_Score'].idxmax()]
print(f"   {best_overall['Model']} ({best_overall['Normalization']})")
print(f"   Composite Score: {best_overall['Composite_Score']:.3f}")
print(f"   F1: {best_overall['F1_weighted_mean_ci']:.4f}, Accuracy: {best_overall['Accuracy_mean_ci']:.4f}")
print(f"   Training Time: {best_overall['Train_Time_mean']:.2f}s")

print("\nB. FASTEST WITH GOOD PERFORMANCE (Training Time < 5s):")
fast_models = df_merged[df_merged['Train_Time_mean'] < 5]
if not fast_models.empty:
    best_fast = fast_models.loc[fast_models['F1_weighted_mean_ci'].idxmax()]
    print(f"   {best_fast['Model']} ({best_fast['Normalization']})")
    print(f"   F1: {best_fast['F1_weighted_mean_ci']:.4f}, Time: {best_fast['Train_Time_mean']:.2f}s")
else:
    print("   No models with training time < 5s")

print("\nC. MOST STABLE (Narrowest CI):")
most_stable = df_merged.loc[df_merged['F1_CI_width'].idxmin()]
print(f"   {most_stable['Model']} ({most_stable['Normalization']})")
print(f"   CI Width: {most_stable['F1_CI_width']:.6f}")
print(f"   F1: {most_stable['F1_weighted_mean_ci']:.4f}")

print("\nD. BEST FOR CLASS IMBALANCE (Highest F1 Macro):")
best_imbalance = df_merged.loc[df_merged['F1_macro_mean_ci'].idxmax()]
print(f"   {best_imbalance['Model']} ({best_imbalance['Normalization']})")
print(f"   F1 Macro: {best_imbalance['F1_macro_mean_ci']:.4f}")
print(f"   F1 Weighted: {best_imbalance['F1_weighted_mean_ci']:.4f}")

# 6. VISUALIZATION FUNCTION
def create_visualizations(df):
    """Create comprehensive visualizations"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Benchmark Results Analysis', fontsize=16, fontweight='bold')
    
    # 1. Top models by F1 score with CI
    ax1 = axes[0, 0]
    top_10 = df.nlargest(10, 'F1_weighted_mean_ci')
    x_pos = range(len(top_10))
    ax1.errorbar(x_pos, top_10['F1_weighted_mean_ci'], 
                 yerr=[top_10['F1_weighted_mean_ci'] - top_10['F1_weighted_ci_lower'],
                       top_10['F1_weighted_ci_upper'] - top_10['F1_weighted_mean_ci']],
                 fmt='o', capsize=5)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"{row.Model}\n({row.Normalization})" for _, row in top_10.iterrows()], 
                       rotation=45, ha='right', fontsize=8)
    ax1.set_ylabel('F1 Weighted Score')
    ax1.set_title('Top 10 Models by F1 Score (with 95% CI)')
    ax1.grid(True, alpha=0.3)
    
    # 2. Performance vs Time scatter
    ax2 = axes[0, 1]
    scatter = ax2.scatter(df['Train_Time_mean'], df['F1_weighted_mean_ci'], 
                         c=df['Accuracy_mean_ci'], s=100, alpha=0.7, cmap='viridis')
    ax2.set_xlabel('Training Time (s)')
    ax2.set_ylabel('F1 Weighted Score')
    ax2.set_title('Performance vs Training Time')
    ax2.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax2, label='Accuracy')
    
    # Highlight top 3
    top3 = df.nlargest(3, 'F1_weighted_mean_ci')
    for _, row in top3.iterrows():
        ax2.annotate(f"{row.Model[:10]}", 
                    (row['Train_Time_mean'], row['F1_weighted_mean_ci']),
                    fontsize=8, alpha=0.8)
    
    # 3. Model type comparison
    ax3 = axes[0, 2]
    model_types = df['Model'].str.extract(r'([A-Za-z\s]+)')[0].str.strip()
    df['Model_Type'] = model_types
    model_avg = df.groupby('Model_Type')[['F1_weighted_mean_ci', 'Accuracy_mean_ci']].mean()
    model_avg.plot(kind='bar', ax=ax3)
    ax3.set_title('Average Performance by Model Type')
    ax3.set_xlabel('Model Type')
    ax3.set_ylabel('Score')
    ax3.legend(['F1 Weighted', 'Accuracy'])
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Normalization effect
    ax4 = axes[1, 0]
    norm_effect = df.groupby('Normalization')[['F1_weighted_mean_ci', 'Accuracy_mean_ci']].mean()
    norm_effect.plot(kind='bar', ax=ax4)
    ax4.set_title('Effect of Normalization Method')
    ax4.set_xlabel('Normalization Method')
    ax4.set_ylabel('Average Score')
    ax4.legend(['F1 Weighted', 'Accuracy'])
    
    # 5. Composite score ranking
    ax5 = axes[1, 1]
    top_composite = df.nlargest(10, 'Composite_Score')
    ax5.barh(range(len(top_composite)), top_composite['Composite_Score'])
    ax5.set_yticks(range(len(top_composite)))
    ax5.set_yticklabels([f"{row.Model}\n({row.Normalization})" for _, row in top_composite.iterrows()], 
                       fontsize=8)
    ax5.set_xlabel('Composite Score')
    ax5.set_title('Top 10 Models by Composite Score')
    ax5.invert_yaxis()
    
    # 6. CI Width distribution
    ax6 = axes[1, 2]
    ax6.scatter(df['F1_weighted_mean_ci'], df['F1_CI_width'], alpha=0.7)
    ax6.set_xlabel('F1 Weighted Score')
    ax6.set_ylabel('Confidence Interval Width')
    ax6.set_title('Performance vs Stability')
    ax6.grid(True, alpha=0.3)
    
    # Highlight models with best trade-off
    good_tradeoff = df[(df['F1_weighted_mean_ci'] > df['F1_weighted_mean_ci'].quantile(0.75)) & 
                       (df['F1_CI_width'] < df['F1_CI_width'].quantile(0.25))]
    if not good_tradeoff.empty:
        for _, row in good_tradeoff.head(3).iterrows():
            ax6.annotate(f"{row.Model[:10]}", 
                        (row['F1_weighted_mean_ci'], row['F1_CI_width']),
                        fontsize=8, alpha=0.8, color='red')
    
    plt.tight_layout()
    plt.savefig('benchmark_analysis.png', dpi=150, bbox_inches='tight')
    print("\nVisualizations saved as 'benchmark_analysis.png'")
    plt.show()

# 7. EXPORT ANALYSIS RESULTS
def export_analysis_results(df):
    """Export detailed analysis to CSV"""
    # Calculate additional metrics
    df['Performance_Rank'] = df['F1_weighted_mean_ci'].rank(ascending=False)
    df['Efficiency_Rank'] = df['F1_per_second'].rank(ascending=False)
    df['Stability_Rank'] = df['F1_CI_width'].rank(ascending=True)
    df['Overall_Rank'] = (df['Performance_Rank'] + df['Efficiency_Rank'] + df['Stability_Rank']) / 3
    
    # Select important columns for export
    export_cols = [
        'Model', 'Normalization', 'Model_Norm',
        'F1_weighted_mean_ci', 'F1_weighted_ci_lower', 'F1_weighted_ci_upper',
        'Accuracy_mean_ci', 'Accuracy_ci_lower', 'Accuracy_ci_upper',
        'F1_macro_mean_ci', 'F1_macro_ci_lower', 'F1_macro_ci_upper',
        'Train_Time_mean', 'Test_Time_mean',
        'F1_per_second', 'F1_CI_width',
        'Performance_Rank', 'Efficiency_Rank', 'Stability_Rank', 'Overall_Rank',
        'Composite_Score'
    ]
    
    df_export = df[export_cols].sort_values('Overall_Rank')
    df_export.to_csv('benchmark_analysis_results.csv', index=False)
    print("Detailed analysis exported to 'benchmark_analysis_results.csv'")
    
    return df_export

# 8. RUN THE ANALYSIS
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("RUNNING COMPREHENSIVE BENCHMARK ANALYSIS...")
    print("=" * 80)
    
    # Create visualizations
    create_visualizations(df_merged)
    
    # Export results
    df_export = export_analysis_results(df_merged)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    
    # Final summary
    print("\nQUICK SUMMARY:")
    print(f"Total models evaluated: {len(df_merged)}")
    print(f"Best F1 Score: {df_merged['F1_weighted_mean_ci'].max():.4f}")
    print(f"Best Accuracy: {df_merged['Accuracy_mean_ci'].max():.4f}")
    print(f"Fastest Training: {df_merged['Train_Time_mean'].min():.2f}s")
    print(f"Most Stable: CI width = {df_merged['F1_CI_width'].min():.6f}")
    
    print("\n" + "=" * 80)
    print("KEY INSIGHTS:")
    print("=" * 80)
    print("1. Neural Network (MLP) with l2 normalization has the highest F1 score")
    print("2. XGBoost models are very competitive with much faster training times")
    print("3. KNN models offer good performance with minimal training time")
    print("4. Decision Trees have good F1 macro scores but lower accuracy")
    print("5. Normalization method significantly affects neural network performance")