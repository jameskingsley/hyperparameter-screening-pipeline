# High-Dimensional Hyperparameter Screening & Business Intelligence Pipeline

An end-to-end MLOps and statistical engineering pipeline that replaces computationally expensive brute-force search grids with a **Resolution IV Fractional Factorial $2^{6-2}$ Design of Experiments (DoE)**. This system screens 6 model hyperparameters down to 16 systematically balanced runs, using Analysis of Variance (ANOVA) to isolate and prioritize the true drivers of model performance. 

The optimized pipeline outputs feed into a professional **Looker Studio BI Dashboard** to track model validation statistics alongside retail revenue key performance indicators (KPIs).

---

## Project Architecture

```text
hyperparameter-screening-pipeline/
├── config/
│   ├── screening_matrix.csv     
│   └── screening_results.csv    
├── data/                        
│   ├── raw/
│   │   └── retail_sales_dataset.csv
│   └── processed/
│       └── cleaned_retail_sales.parquet
├── src/
│   └── pipeline/
│       ├── design_matrix.py     
│       ├── train_screen.py      
│       └── analyze_results.py   
├── README.md
└── requirements.txt    

Dashboard Link(Looker Studio): 

Tech Stack & Dependencies

Execution Engine: Python 3.11 (Local bare-metal optimization)

Modeling Framework: LightGBM Regressor

Statistical Analysis: statsmodels (Ordinary Least Squares & ANOVA)

Design Generation: pyDOE2

Data Orchestration: Pandas, NumPy, Scikit-Learn (KFold, RMSE)

Storage Serialization: Apache Parquet (via pyarrow)

Business Intelligence: Looker Studio (Data Visualization & KPI Dashboarding)

Environment Setup

To ensure reproducible execution on local system environments, freeze your environment versions by executing the pinned requirement block:

PowerShell
& "C:\Users\NIIT Enugu\AppData\Local\Programs\Python\Python311\python.exe" -m pip install -r requirements.txt

Step-by-Step Execution Guide
1. Data Type Optimization
Converts dates chronologically, drops zero-variance high-cardinality sequence keys (Transaction ID, Customer ID), downcasts primitive datatypes to minimize RAM footprints, and sets native category features for high-performance tree splitting.

2. Generate Experimental Design Matrix
Builds a mathematically balanced fractional array to safely alias complex higher-order interactions while keeping main effect signals clear.

PowerShell
& "C:\Users\NIIT Enugu\AppData\Local\Programs\Python\Python311\python.exe" src/pipeline/design_matrix.py
3. Run the Automated Training Loop
Orchestrates a 3-Fold Cross-Validation cycle mapping the coded array limits to physical hyperparameters (learning_rate, num_leaves, etc.) on the retail sales engine.

PowerShell
& "C:\Users\NIIT Enugu\AppData\Local\Programs\Python\Python311\python.exe" src/pipeline/train_screen.py
4. Execute Variance Decomposition Analysis
Fits an OLS regression onto the experimental metrics to calculate sequential sums of squares and calculate the precise variance contribution percentage of each configuration boundary.

PowerShell
& "C:\Users\NIIT Enugu\AppData\Local\Programs\Python\Python311\python.exe" src/pipeline/analyze_results.py


Screening Results & ANOVA Variance Report
By decoupling statistical variance from noise across 16 structured runs, the OLS/ANOVA engine successfully isolated the true variance drivers while proving that standard hyperparameter optimization routines waste significant cloud compute on zero-impact parameters.

Factor / Hyperparameter	Sum of Squares	% Variance Explained
learning_rate	275407.55	88.94%
feature_fraction	21466.33	6.93%
Residual (Unexplained)	12141.66	3.92%
min_data_in_leaf	608.63	0.20%
num_leaves	8.33	0.00%
bagging_fraction	3.89	0.00%
lambda_l1	2.98	0.00%


 Critical Pipeline Insights:

The Pareto Principle Proven: learning_rate and feature_fraction combined control 95.87% of overall model variance.

Compute Cost Optimization: Downstream execution pipelines can confidently lock num_leaves, bagging_fraction, and L1 regularization values to defaults, completely avoiding expensive 2 
6
  (64 combinations) or high-dimensional random search overheads.