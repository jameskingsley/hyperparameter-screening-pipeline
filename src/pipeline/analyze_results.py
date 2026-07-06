import sys
sys.path.append(r"C:\Users\NIIT Enugu\AppData\Local\Programs\Python\Python311\Lib\site-packages")

import os
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols

def analyze_screening_variance():
    results_path = r"config\screening_results.csv"
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Screening results file not found at {results_path}. Run train_screen.py first!")
        
    # Read the consolidated experimental run logs
    df = pd.read_csv(results_path)
    
    formula = "rmse ~ learning_rate + num_leaves + min_data_in_leaf + feature_fraction + bagging_fraction + lambda_l1"
    
    print("Fitting Ordinary Least Squares (OLS) model on design matrix features...")
    model = ols(formula, data=df).fit()
    
    # Generate Type I sequential Sum of Squares table
    anova_table = sm.stats.anova_lm(model, typ=1)
    
    # Calculate Explicit Percentage Contribution of each factor to overall model variance
    total_ss = anova_table["sum_sq"].sum()
    anova_table["variance_contribution_pct"] = (anova_table["sum_sq"] / total_ss) * 100
    
    # Formatting and sorting results
    sorted_anova = anova_table.dropna(subset=["variance_contribution_pct"]).sort_values(
        by="variance_contribution_pct", ascending=False
    )
    
    print("\n" + "="*60)
    print("         DOE HYPERPARAMETER SCREENING REPORT (ANOVA)       ")
    print("="*60)
    print(f"{'Factor / Hyperparameter':<25} | {'Sum of Squares':<15} | {'% Variance Explained':<20}")
    print("-"*60)
    
    for factor, row in sorted_anova.iterrows():
        print(f"{factor:<25} | {row['sum_sq']:<15.2f} | {row['variance_contribution_pct']:<19.2f}%")
        
    print("="*60)
    
    # Highlight critical parameters
    top_factors = sorted_anova.index[:2].tolist()
    print(f"\nCRITICAL DIRECTIVE: Prioritize downstream tuning on: {top_factors}")

if __name__ == "__main__":
    analyze_screening_variance()