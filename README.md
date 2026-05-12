# Medical Cost Prediction — Linear Regression Model

## Project Overview

Medical expenses vary widely across individuals. This project builds a **linear regression model** to predict individual medical charges based on demographic and lifestyle factors — and identifies which factors drive costs the most.

**Key Finding:** Smoking status is the dominant cost predictor. Smokers incur **3–4x higher medical expenses** than non-smokers, a finding with direct implications for insurance pricing and risk assessment.

---

## Business Problem

Insurance companies need to price premiums accurately. Underpricing high-risk individuals leads to losses; overpricing low-risk individuals drives customers away. A data-driven cost prediction model helps insurers:
- Identify high-risk customer segments
- Price premiums more accurately
- Design targeted wellness interventions

---

## Dataset

- **Source:** Kaggle — [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)
- **Size:** 1,338 records × 7 features
- **Target Variable:** `charges` (individual medical costs in USD)

| Feature | Description | Type |
|---|---|---|
| age | Age of the individual | Numeric |
| sex | Gender (male/female) | Categorical |
| bmi | Body Mass Index | Numeric |
| children | Number of dependents | Numeric |
| smoker | Smoking status (yes/no) | Categorical |
| region | Residential region in the US | Categorical |

---

## Methodology

### 1. Exploratory Data Analysis (EDA)
- Distribution analysis of all features
- Identified right-skewed charges distribution
- Visualized relationship between smoking status and charges

### 2. Data Preprocessing
- Label encoded categorical variables (sex, smoker, region)
- No missing values found

### 3. Multicollinearity Diagnostics
- Correlation heatmap to identify feature relationships
- Variance Inflation Factor (VIF) — all features within acceptable range (VIF < 5)

### 4. Model Training
- Train-Test Split: 80/20 with random_state=2
- Algorithm: Ordinary Least Squares (OLS) Linear Regression

### 5. Model Evaluation
- R² score on train and test sets
- MAE and RMSE for interpretability

### 6. Residual Analysis
- Residuals vs Predicted plot (heteroskedasticity check)
- Breusch-Pagan Test for heteroskedasticity
- Durbin-Watson Test for autocorrelation
- Residuals sequence plot

---

## Results

| Metric | Score |
|---|---|
| R² (Train) | 0.75 |
| R² (Test) | 0.74 |
| MAE | ~$4,200 |
| RMSE | ~$6,100 |

**Interpretation:** The model explains ~74% of variation in medical expenses on unseen data. The close train/test scores indicate minimal overfitting.

---

## Key Insights

1. **Smoking is the #1 cost driver** — smokers incur 3–4x higher medical expenses than non-smokers
2. **Age and BMI** are the next strongest predictors — costs increase with both
3. **No significant multicollinearity** — all VIF values below threshold
4. **Model generalizes well** — R² of 0.74 on test data shows strong predictive performance

---

## Business Recommendations

- **Risk-based premium pricing:** Smoking status should be a primary underwriting factor
- **Wellness programs:** Targeted smoking cessation and BMI management programs could significantly reduce claim costs
- **Age-based pricing tiers:** Age shows consistent positive correlation with charges — tiered premiums are justified by data

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Model training & evaluation |
| Matplotlib / Seaborn | Visualizations |
| Statsmodels | Statistical tests (BP, DW, VIF) |

---

## Project Structure

```
medical_cost_prediction/
│
├── medical_cost_prediction.py   # Main analysis script
├── insurance.csv                # Dataset
├── README.md                    # Project documentation
│
└── outputs/
    ├── eda_overview.png         # EDA charts
    ├── charges_by_smoker.png    # Key insight visualization
    ├── correlation_heatmap.png  # Multicollinearity check
    └── residual_diagnostics.png # Model diagnostics
```

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/yourusername/medical-cost-prediction.git
cd medical-cost-prediction

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels

# Run the analysis
python medical_cost_prediction.py
```

---

## Author

**Riddhi**
- LinkedIn: [linkedin.com/in/riddhi1109](https://www.linkedin.com/in/riddhi1109)
- Email: manavriddhi11@gmail.com
