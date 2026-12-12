# Customer Churn Prediction & Business Insight System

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
