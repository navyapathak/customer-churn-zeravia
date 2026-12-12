from pathlib import Path
import nbformat as nbf


base = Path(r"C:\Users\Admin\Desktop\zeravia mini project")
notebook = nbf.v4.new_notebook()
notebook["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3"},
}

cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""# Customer Churn Prediction & Business Insight System

**Student:** [Student Name]

**Client:** A subscription-based telecommunications company

**Objective:** Identify customers likely to stop using the service, explain the main churn drivers, and provide practical retention recommendations.

This notebook uses the public IBM Telco Customer Churn dataset: 7,043 customer records and the `Churn` target column. It follows the complete beginner-to-intermediate AI/ML workflow requested in the Zeravia mini-project assignment.""")

code("""from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
    mean_absolute_error, mean_squared_error, r2_score
)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

DATA_PATH = Path("Telco-Customer-Churn.csv")
OUTPUT_DIR = Path("visualisations")
OUTPUT_DIR.mkdir(exist_ok=True)
""")

md("""## 1. Business problem and data definition

**Churn meaning:** `Churn = Yes` means the customer left the service during the observation period. `Churn = No` means the customer remained.

**Business impact:** Retaining an existing customer is generally less expensive than acquiring a replacement. The model enables targeted outreach, but it is a prioritisation aid rather than a certainty.

**Success focus:** Recall for churners is important because missed churners represent lost customers. Precision is also monitored to avoid wasting retention resources.""")

code("""df = pd.read_csv(DATA_PATH)

print("Shape:", df.shape)
df.head()""")

code("""df.info()
df.describe(include="all").T""")

md("""## 2. Data cleaning and preparation

The initial inspection below treats `TotalCharges` as numeric, as it should represent customer spend. Any blank values are converted to missing values and repaired as part of preprocessing rather than changed arbitrarily.""")

code("""print("Duplicate rows:", df.duplicated().sum())
print("Missing values (raw):")
print(df.isna().sum())

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["ChurnFlag"] = df["Churn"].map({"No": 0, "Yes": 1})

print("\\nDuplicate customer IDs:", df["customerID"].duplicated().sum())
print("Missing TotalCharges:", df["TotalCharges"].isna().sum())
print("Churn counts:")
print(df["Churn"].value_counts())""")

md("""Cleaning decisions:

- Customer ID is an identifier, not a predictive feature.
- `TotalCharges` is converted from text to numeric.
- Blank `TotalCharges` values remain missing and are median-imputed in the model pipeline.
- `Churn` is retained as the readable label and converted to `ChurnFlag` for modelling.
- Duplicates are checked; none are silently removed unless observed in the data.""")

md("""## 3. Exploratory data analysis

The following summaries compare tenure, charges, contract type and service characteristics across churn and retained customers.""")

code("""summary = df.groupby("Churn").agg(
    customer_count=("customerID", "count"),
    average_tenure=("tenure", "mean"),
    median_monthly_charges=("MonthlyCharges", "median"),
    median_total_charges=("TotalCharges", "median")
).round(2)
summary""")

code("""pd.crosstab(df["Contract"], df["Churn"], normalize="index").mul(100).round(1)""")

code("""pd.crosstab(df["InternetService"], df["Churn"], normalize="index").mul(100).round(1)""")

md("""## 4. Visualisations

Each chart is saved to `visualisations/` and also displayed below.""")

code("""fig, ax = plt.subplots(figsize=(7, 4))
sns.countplot(data=df, x="Churn", hue="Churn", palette={"No": "#55A868", "Yes": "#C44E52"}, legend=False, ax=ax)
ax.set_title("Customer Churn Distribution")
ax.set_xlabel("Churn outcome")
ax.set_ylabel("Number of customers")
for container in ax.containers:
    ax.bar_label(container)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_churn_distribution.png", bbox_inches="tight")
plt.show()

print("Interpretation: The dataset contains retained and churned customers, but retained customers form the larger class.")""")

code("""fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(data=df, x="tenure", hue="Churn", bins=20, kde=True, multiple="stack", ax=ax)
ax.set_title("Tenure Distribution by Churn Status")
ax.set_xlabel("Tenure (months)")
ax.set_ylabel("Number of customers")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_tenure_by_churn.png", bbox_inches="tight")
plt.show()

print("Interpretation: Churn is commonly concentrated among customers with low tenure, suggesting early lifecycle retention is important.")""")

code("""fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn", palette={"No": "#55A868", "Yes": "#C44E52"}, legend=False, ax=ax)
ax.set_title("Monthly Charges by Churn Status")
ax.set_xlabel("Churn outcome")
ax.set_ylabel("Monthly charges ($)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_monthly_charges_by_churn.png", bbox_inches="tight")
plt.show()

print("Interpretation: Churned customers may have higher median monthly charges, but the distributions overlap.")""")

code("""fig, ax = plt.subplots(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn", palette={"No": "#55A868", "Yes": "#C44E52"}, ax=ax)
ax.set_title("Churn by Contract Type")
ax.set_xlabel("Contract type")
ax.set_ylabel("Number of customers")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_contract_vs_churn.png", bbox_inches="tight")
plt.show()

print("Interpretation: Month-to-month customers generally show a higher churn proportion than customers on longer contracts.")""")

code("""fig, ax = plt.subplots(figsize=(8, 5))
sns.countplot(data=df, x="InternetService", hue="Churn", palette={"No": "#55A868", "Yes": "#C44E52"}, ax=ax)
ax.set_title("Churn by Internet Service")
ax.set_xlabel("Internet service")
ax.set_ylabel("Number of customers")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_internet_service_vs_churn.png", bbox_inches="tight")
plt.show()

print("Interpretation: Internet service type is associated with different churn proportions and should be investigated operationally.")""")

code("""fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=df.sample(1500, random_state=42), x="tenure", y="MonthlyCharges",
                hue="Churn", palette={"No": "#55A868", "Yes": "#C44E52"}, alpha=0.55, ax=ax)
ax.set_title("Tenure vs Monthly Charges")
ax.set_xlabel("Tenure (months)")
ax.set_ylabel("Monthly charges ($)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "06_tenure_vs_monthly_charges.png", bbox_inches="tight")
plt.show()

print("Interpretation: Churn appears across many charge levels, especially among lower-tenure customers.")""")

md("""## 5. Statistics and outlier analysis

Central tendency and dispersion are calculated for the three most important numerical measures. IQR identifies potential outliers without automatically deleting them.""")

code("""numeric_columns = ["tenure", "MonthlyCharges", "TotalCharges"]
stats = df[numeric_columns].agg(["count", "mean", "median", "std", "min", "max"]).T

outlier_summary = []
for column in numeric_columns:
    clean = df[column].dropna()
    q1, q3 = clean.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_count = ((clean < lower) | (clean > upper)).sum()
    outlier_summary.append([column, q1, q3, iqr, lower, upper, outlier_count])

outliers = pd.DataFrame(
    outlier_summary,
    columns=["Feature", "Q1", "Q3", "IQR", "Lower fence", "Upper fence", "Outlier count"]
)
display(stats)
display(outliers)

print("Business interpretation: The IQR method is a diagnostic, not a reason to delete unusual customers. High charges or low tenure may be meaningful segments requiring specific action.")""")

md("""## 6. Preprocessing and train-test split

The raw data is split before fitting preprocessing components. The training set is used to learn missing-value, scaling and encoding rules; the test set is held back for unbiased evaluation.

- Numeric features: median imputation + standard scaling
- Categorical features: most-frequent imputation + one-hot encoding
- Target: `ChurnFlag`
- ID and original `Churn` text are excluded""")

code("""feature_columns = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
]

X = df[feature_columns].copy()
y = df["ChurnFlag"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("Training rows:", X_train.shape[0])
print("Test rows:", X_test.shape[0])

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])""")

md("""## 7. Logistic Regression churn model""")

code("""logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

logistic_model.fit(X_train, y_train)
y_pred = logistic_model.predict(X_test)
y_probability = logistic_model.predict_proba(X_test)[:, 1]

metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1-score": f1_score(y_test, y_pred)
}
pd.DataFrame(metrics, index=["Logistic Regression"]).T""")

code("""cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Remain", "Churn"])
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(ax=ax, cmap="Blues", values_format="d")
ax.set_title("Churn Classification Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "07_churn_confusion_matrix.png", bbox_inches="tight")
plt.show()

tn, fp, fn, tp = cm.ravel()
print(f"True negatives: {tn}; False positives: {fp}; False negatives: {fn}; True positives: {tp}")
print("Client view: False negatives are missed churners. False positives are customers unnecessarily offered a retention intervention.")""")

md("""## 8. Linear Regression extension

This separate regression model predicts `MonthlyCharges` as a continuous amount. It demonstrates that regression evaluates numeric prediction, not binary churn.""")

code("""linear_features = [
    "tenure", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod"
]
X_linear = df[linear_features]
y_linear = df["MonthlyCharges"]

Xl_train, Xl_test, yl_train, yl_test = train_test_split(
    X_linear, y_linear, test_size=0.20, random_state=42
)

linear_numeric = X_linear.select_dtypes(include=np.number).columns.tolist()
linear_categorical = X_linear.select_dtypes(exclude=np.number).columns.tolist()

linear_preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), linear_numeric),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), linear_categorical)
])

linear_model = Pipeline([
    ("preprocessor", linear_preprocessor),
    ("regressor", LinearRegression())
])

linear_model.fit(Xl_train, yl_train)
yl_pred = linear_model.predict(Xl_test)

linear_metrics = pd.DataFrame({
    "MAE ($)": [mean_absolute_error(yl_test, yl_pred)],
    "RMSE ($)": [np.sqrt(mean_squared_error(yl_test, yl_pred))],
    "R-squared": [r2_score(yl_test, yl_pred)]
}, index=["Linear Regression"])
linear_metrics""")

md("""## 9. Feature interpretation

For logistic regression, positive coefficients increase predicted churn risk; negative coefficients reduce predicted churn risk. Coefficients depend on the fitted encoding and should be interpreted as associations, not causation.""")

code("""encoded_names = logistic_model.named_steps["preprocessor"].get_feature_names_out()
coefficients = logistic_model.named_steps["classifier"].coef_[0]

feature_importance = pd.DataFrame({
    "Feature": encoded_names,
    "Coefficient": coefficients,
    "AbsoluteCoefficient": np.abs(coefficients)
}).sort_values("AbsoluteCoefficient", ascending=False)

feature_importance.head(15).round(4)""")

code("""top_features = feature_importance.head(12).sort_values("Coefficient")
fig, ax = plt.subplots(figsize=(9, 6))
colors = ["#C44E52" if value > 0 else "#55A868" for value in top_features["Coefficient"]]
ax.barh(top_features["Feature"], top_features["Coefficient"], color=colors)
ax.axvline(0, color="black", linewidth=1)
ax.set_title("Top Logistic Regression Features")
ax.set_xlabel("Coefficient (association with churn)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "08_feature_coefficients.png", bbox_inches="tight")
plt.show()

print("Red indicates features associated with higher churn risk; green indicates features associated with lower churn risk.")""")

md("""## 10. Client risk segmentation

Each test-customer receives a churn probability. Practical bands are:

- **Higher Risk:** probability >= 0.70
- **Moderate Risk:** probability from 0.40 to below 0.70
- **Lower Risk:** probability below 0.40

These thresholds are adjustable based on the client's retention capacity and campaign cost.""")

code("""risk_results = X_test.copy()
risk_results["ActualChurn"] = y_test
risk_results["ChurnProbability"] = y_probability

risk_results["RiskCategory"] = pd.cut(
    risk_results["ChurnProbability"],
    bins=[-np.inf, 0.40, 0.70, np.inf],
    labels=["Lower Risk", "Moderate Risk", "Higher Risk"]
)

risk_summary = risk_results.groupby("RiskCategory", observed=False).agg(
    Customers=("ChurnProbability", "count"),
    AverageChurnProbability=("ChurnProbability", "mean"),
    ObservedChurnRate=("ActualChurn", "mean")
).reset_index()
risk_summary["AverageChurnProbability"] = risk_summary["AverageChurnProbability"].round(3)
risk_summary["ObservedChurnRate"] = risk_summary["ObservedChurnRate"].round(3)
risk_summary""")

code("""risk_results.head(10)[[
    "tenure", "Contract", "MonthlyCharges", "ChurnProbability", "RiskCategory"
]].round({"MonthlyCharges": 2, "ChurnProbability": 3})""")

md("""## 11. Business recommendations

1. **Launch an early-tenure welcome and success programme:** low tenure is strongly associated with churn. Use onboarding calls and 30/60/90-day checks.
2. **Target month-to-month customers with conversion incentives:** encourage one-year or two-year contracts where customers receive clear, fair value.
3. **Review high monthly-charge customer experience:** offer plan reviews or usage-based options for customers whose bill appears poor value.
4. **Provide focused support for fibre or at-risk service segments:** investigate service quality, complaints and support contacts among customers in higher-risk cohorts.
5. **Create a priority retention queue:** allocate higher-cost interventions to Higher Risk customers and lower-cost automation to Moderate Risk customers.
6. **Test and measure campaigns:** compare retained and non-retained outcomes in each intervention cohort rather than assuming the model itself caused success.

## 12. Concise client report

- **Dataset:** 7,043 Telco customers; target is `Churn`.
- **Cleaning:** blank `TotalCharges` values are median-imputed; categorical and numeric preprocessing is learned only from training data.
- **EDA:** tenure, contract type and monthly charges show important churn differences.
- **Model:** logistic regression provides the churn probability and classification.
- **Regression:** linear regression predicts monthly charges and helps distinguish the two supervised-learning task types.
- **Recommended action:** prioritise the test model's risk bands for targeted, measured retention programs.

**Limitations:** This is a historical, introductory dataset. It cannot prove causation or guarantee future performance. Re-train and validate on production data before operational use.""")

notebook.cells = cells
notebook = nbf.v4.new_notebook(cells=cells)
notebook["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3"},
}
with open(base / "Customer_Churn_Prediction.ipynb", "w", encoding="utf-8") as f:
    nbf.write(notebook, f)

readme = """# Customer Churn Prediction & Business Insight System

## Overview
An introductory, end-to-end churn analysis for a subscription-based telecommunications client. The project includes data cleaning, EDA, 7 visualisations, IQR analysis, logistic regression, linear regression, model interpretation and customer risk segmentation.

## Files
- `Customer_Churn_Prediction.ipynb` - complete reproducible notebook
- `Telco-Customer-Churn.csv` - source dataset
- `visualisations/` - generated PNG charts
- `build_project.py` - notebook construction script

## Dataset source
IBM Telco Customer Churn dataset, mirrored at:
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

The data contains 7,043 customer records. The target is `Churn`.

## Setup
```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn nbformat jupyter
```

Open and run the notebook:
```bash
jupyter notebook Customer_Churn_Prediction.ipynb
```

To execute it from the command line:
```bash
jupyter nbconvert --execute --to notebook --inplace Customer_Churn_Prediction.ipynb
```

## Libraries used
- pandas and NumPy for loading, cleaning and statistics
- Matplotlib and seaborn for visualisation
- scikit-learn for preprocessing, logistic/linear regression and metrics

## Key workflow
Business objective -> loading -> cleaning -> EDA -> visualisation -> statistics -> preprocessing -> train/test split -> churn classification -> linear regression extension -> feature interpretation -> risk bands -> recommendations

## Main findings
- Churn concentration is higher among lower-tenure customers.
- Month-to-month contracts are associated with more churn than longer contracts.
- Monthly charges and service/contract features provide useful predictive signals.
- The coefficient plot is descriptive; coefficients indicate association, not causation.

## Risk bands
- Higher Risk: predicted probability >= 0.70
- Moderate Risk: predicted probability >= 0.40 and < 0.70
- Lower Risk: predicted probability < 0.40

## Important note
The notebook is for educational and decision-support purposes. Validate performance and fair use on representative, current client data before operational deployment.
"""
(base / "README.md").write_text(readme, encoding="utf-8")
print("Created notebook and README")
