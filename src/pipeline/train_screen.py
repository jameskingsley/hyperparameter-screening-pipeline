import sys
sys.path.append(r"C:\Users\NIIT Enugu\AppData\Local\Programs\Python\Python311\Lib\site-packages")

import os
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_error

def map_parameters(row):
    """Maps coded factors (-1, 1) to physical LightGBM hyperparameter space."""
    return {
        "learning_rate":    0.01 if row["learning_rate"] == -1 else 0.2,
        "num_leaves":       15 if row["num_leaves"] == -1 else 63,
        "min_data_in_leaf":  10 if row["min_data_in_leaf"] == -1 else 50,
        "feature_fraction":  0.6 if row["feature_fraction"] == -1 else 1.0,
        "bagging_fraction":  0.6 if row["bagging_fraction"] == -1 else 1.0,
        "lambda_l1":         0.0 if row["lambda_l1"] == -1 else 10.0,
        "verbosity":         -1,
        "random_state":      42
    }

def run_screening_pipeline():
    # Load the cleaned data
    data_path = r"data\cleaned\cleaned_retail_sales.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Cleaned dataset not found at {data_path}. Run your cleaning notebook first!")
        
    df = pd.read_parquet(data_path)
    
    # Separate features and target (Predicting Total Amount)
    X = df.drop(columns=["Total Amount", "Date"])
    y = df["Total Amount"]
    
    # 2. Load the design matrix
    matrix_path = r"config\screening_matrix.csv"
    design_matrix = pd.read_csv(matrix_path)
    
    results = []
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    
    print(f"Starting screening execution across {len(design_matrix)} fractional runs...\n")
    
    # Loop through the experimental design
    for idx, row in design_matrix.iterrows():
        params = map_parameters(row)
        cv_scores = []
        
        # 3-Fold Cross Validation loop
        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            model = lgb.LGBMRegressor(**params)
            model.fit(X_train, y_train)
            
            preds = model.predict(X_val)
            rmse = root_mean_squared_error(y_val, preds)
            cv_scores.append(rmse)
            
        mean_rmse = np.mean(cv_scores)
        print(f"Run {idx+1:02d}/16 | RMSE: {mean_rmse:.2f} | LR: {params['learning_rate']}, Leaves: {params['num_leaves']}")
        
        # Keep track of results indexed back to the coded values
        run_record = row.to_dict()
        run_record["rmse"] = mean_rmse
        results.append(run_record)
        
    # Save metrics back for statistical ANOVA processing
    results_df = pd.DataFrame(results)
    results_df.to_csv(r"config\screening_results.csv", index=False)
    print("\nAll 16 runs complete! Results saved to config/screening_results.csv")

if __name__ == "__main__":
    run_screening_pipeline()