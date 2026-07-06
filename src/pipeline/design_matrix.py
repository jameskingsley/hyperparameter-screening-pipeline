# src/pipeline/design_matrix.py
import sys
sys.path.append(r"C:\Users\NIIT Enugu\AppData\Local\Programs\Python\Python311\Lib\site-packages")

import os
import pandas as pd
import numpy as np
from pyDOE2 import fracfact

def generate_screening_matrix(output_path="config/screening_matrix.csv"):
    """
    Generates a 2^(6-2) Resolution IV fractional factorial design matrix 
    for 6 hyperparameters and saves it to a configuration CSV.
    """
    print("Generating Resolution IV Fractional Factorial Design (2^(6-2))...")
    
    # 6 factors: a, b, c, d are the base factors (16 runs).
    design = fracfact("a b c d abcd abc")
    
    # Define our 6 target hyperparameter factors
    factors = [
        "learning_rate",
        "num_leaves",
        "min_data_in_leaf",
        "feature_fraction",
        "bagging_fraction",
        "lambda_l1"
    ]
    
    # Creating the DataFrame with coded factors (-1.0 and 1.0)
    df_design = pd.DataFrame(design, columns=factors)
    
    # Ensuring the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Saving the coded matrix
    df_design.to_csv(output_path, index=False)
    print(f"Successfully generated and saved 16-run matrix to: {output_path}")
    return df_design

if __name__ == "__main__":
    matrix = generate_screening_matrix()
    print("\n Generated Coded Matrix (First 5 Rows) ")
    print(matrix.head())