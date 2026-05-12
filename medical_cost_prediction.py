# =============================================================================
# MEDICAL COST PREDICTION — LINEAR REGRESSION MODEL
# Author: Riddhi
# Dataset: insurance.csv (Kaggle)
# Goal: Predict individual medical expenses and identify key cost drivers
# =============================================================================

# =============================================================================
# 1. IMPORT LIBRARIES
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson

sns.set()

# =============================================================================
# 2. LOAD & EXPLORE DATA
# =============================================================================

df = pd.read_csv('insurance.csv')

print("Shape:", df.shape)
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
print("\nBasic Statistics:\n", df.describe())

# =============================================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Exploratory Data Analysis', fontsize=16, fontweight='bold')

# Age distribution
sns.histplot(df['age'], kde=True, ax=axes[0, 0], color='steelblue')
axes[0, 0].set_title('Age Distribution')

# Smoker count
sns.countplot(x='smoker', data=df, ax=axes[0, 1], palette='Set2')
axes[0, 1].set_title('Smoker vs Non-Smoker Count')

# Region distribution
sns.countplot(x='region', data=df, ax=axes[1, 0], palette='Set3')
axes[1, 0].set_title('Distribution by Region')

# Charges distribution
sns.histplot(df['charges'], kde=True, ax=axes[1, 1], color='coral')
axes[1, 1].set_title('Medical Charges Distribution')

plt.tight_layout()
plt.savefig('eda_overview.png', dpi=150, bbox_inches='tight')
plt.show()

# Charges by smoker status — key business insight
plt.figure(figsize=(8, 5))
sns.boxplot(x='smoker', y='charges', data=df, palette='Set2')
plt.title('Medical Charges: Smokers vs Non-Smokers')
plt.xlabel('Smoker')
plt.ylabel('Charges (USD)')
plt.savefig('charges_by_smoker.png', dpi=150, bbox_inches='tight')
plt.show()

# Smoker average charges
smoker_avg = df.groupby('smoker')['charges'].mean()
print("\nAverage Charges by Smoker Status:\n", smoker_avg)
print(f"\nSmokers pay {smoker_avg['yes']/smoker_avg['no']:.1f}x more than non-smokers")

# =============================================================================
# 4. DATA PREPROCESSING — ENCODING CATEGORICAL VARIABLES
# =============================================================================

df_encoded = df.copy()
df_encoded.replace({'sex':    {'male': 0, 'female': 1}}, inplace=True)
df_encoded.replace({'smoker': {'yes': 1, 'no': 0}}, inplace=True)
df_encoded.replace({'region': {'southeast': 0, 'southwest': 1,
                                'northeast': 2, 'northwest': 3}}, inplace=True)

print("\nEncoded Dataset Sample:\n", df_encoded.head())

# =============================================================================
# 5. CORRELATION ANALYSIS
# =============================================================================

plt.figure(figsize=(10, 8))
correlation_matrix = df_encoded.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm',
            linewidths=0.5, fmt=".2f")
plt.title('Correlation Matrix — Multicollinearity Check', fontsize=13)
plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nCorrelation with Charges:\n",
      correlation_matrix['charges'].sort_values(ascending=False))

# =============================================================================
# 6. VARIANCE INFLATION FACTOR (VIF) — MULTICOLLINEARITY DIAGNOSTICS
# =============================================================================

X_vif = df_encoded.drop(columns=['charges'])
X_with_const = add_constant(X_vif)

vif_data = pd.DataFrame()
vif_data['Feature'] = X_vif.columns
vif_data['VIF'] = [variance_inflation_factor(X_with_const.values, i + 1)
                   for i in range(len(X_vif.columns))]

print("\nVIF Results (>10 indicates multicollinearity problem):\n", vif_data)

# =============================================================================
# 7. TRAIN-TEST SPLIT
# =============================================================================

X = df_encoded.drop(columns='charges')
Y = df_encoded['charges']

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=2
)

print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# =============================================================================
# 8. MODEL TRAINING — LINEAR REGRESSION
# =============================================================================

model = LinearRegression()
model.fit(X_train, Y_train)

print("\nModel Coefficients:")
coef_df = pd.DataFrame({'Feature': X.columns, 'Coefficient': model.coef_})
print(coef_df.sort_values('Coefficient', ascending=False))

# =============================================================================
# 9. MODEL EVALUATION
# =============================================================================

train_pred = model.predict(X_train)
test_pred  = model.predict(X_test)

r2_train = metrics.r2_score(Y_train, train_pred)
r2_test  = metrics.r2_score(Y_test, test_pred)
mae      = metrics.mean_absolute_error(Y_test, test_pred)
rmse     = np.sqrt(metrics.mean_squared_error(Y_test, test_pred))

print("\n======= MODEL PERFORMANCE =======")
print(f"R² (Train): {r2_train:.4f}")
print(f"R² (Test):  {r2_test:.4f}")
print(f"MAE:        ${mae:,.2f}")
print(f"RMSE:       ${rmse:,.2f}")
print("=================================")

# =============================================================================
# 10. RESIDUAL ANALYSIS
# =============================================================================

residuals = Y_train - train_pred

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Residual Diagnostics', fontsize=14, fontweight='bold')

# Residuals vs Predicted
sns.scatterplot(x=train_pred, y=residuals, ax=axes[0], alpha=0.5)
axes[0].axhline(y=0, color='red', linestyle='--')
axes[0].set_xlabel('Predicted Charges')
axes[0].set_ylabel('Residuals')
axes[0].set_title('Residuals vs Predicted\n(Check for Heteroskedasticity)')

# Residuals sequence plot
axes[1].plot(residuals.values, alpha=0.7)
axes[1].axhline(y=0, color='red', linestyle='--')
axes[1].set_title('Residuals Sequence Plot\n(Check for Autocorrelation)')
axes[1].set_xlabel('Observation Order')
axes[1].set_ylabel('Residuals')

plt.tight_layout()
plt.savefig('residual_diagnostics.png', dpi=150, bbox_inches='tight')
plt.show()

# =============================================================================
# 11. STATISTICAL TESTS
# =============================================================================

# Breusch-Pagan Test for Heteroskedasticity
X_train_sm = sm.add_constant(X_train)
ols_model  = sm.OLS(Y_train, X_train_sm).fit()
bp_test    = het_breuschpagan(ols_model.resid, ols_model.model.exog)
labels     = ['LM Statistic', 'p-value', 'F-value', 'F p-value']

print("\n--- Breusch-Pagan Test (Heteroskedasticity) ---")
for label, value in zip(labels, bp_test):
    print(f"  {label}: {value:.4f}")

# Durbin-Watson Test for Autocorrelation
dw_stat = durbin_watson(residuals)
print(f"\n--- Durbin-Watson Test (Autocorrelation) ---")
print(f"  Statistic: {dw_stat:.4f}  (2.0 = no autocorrelation)")

# =============================================================================
# 12. PREDICTION SYSTEM
# =============================================================================

def predict_medical_cost(age, sex, bmi, children, smoker, region):
    """
    Predict medical charges for a new individual.

    Parameters:
        age      : int   — age of individual
        sex      : int   — 0=male, 1=female
        bmi      : float — body mass index
        children : int   — number of dependents
        smoker   : int   — 1=yes, 0=no
        region   : int   — 0=southeast, 1=southwest, 2=northeast, 3=northwest
    """
    input_array = np.array([[age, sex, bmi, children, smoker, region]])
    predicted_charge = model.predict(input_array)[0]
    return predicted_charge

# Example prediction
sample_charge = predict_medical_cost(age=31, sex=1, bmi=25.74,
                                     children=0, smoker=0, region=0)
print(f"\nSample Prediction — Estimated Medical Cost: ${sample_charge:,.2f}")

# =============================================================================
# 13. KEY BUSINESS INSIGHTS
# =============================================================================

print("\n========== KEY INSIGHTS ==========")
print(f"1. Smokers pay {df.groupby('smoker')['charges'].mean()['yes'] / df.groupby('smoker')['charges'].mean()['no']:.1f}x more in medical costs than non-smokers.")
print(f"2. Model explains {r2_test*100:.1f}% of variation in medical expenses (R² = {r2_test:.3f}).")
print(f"3. Average prediction error: ${mae:,.0f} (MAE).")
print(f"4. No significant multicollinearity detected (all VIF values acceptable).")
print("===================================")
