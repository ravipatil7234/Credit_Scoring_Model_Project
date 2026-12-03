# Credit Scoring Model (Machine Learning)

## Project objective
Train a binary classification model to estimate whether a credit record belongs to the `good` or `bad` class, using historical tabular data.

**Important:** This is an educational internship project. It is not suitable for real lending decisions. Credit decisions are high-impact and require lawful data use, fairness testing, explainability, security, human review, and independent validation.

## Files
- `train_model.py` — loads data, preprocesses numeric and categorical columns, compares Logistic Regression, Decision Tree and Random Forest, evaluates the selected model, and saves it.
- `predict.py` — loads the saved model and predicts for one example applicant.
- `sample_credit_data.csv` — synthetic demonstration data only; it is not real customer data.
- `requirements.txt` — required Python libraries.

## 1. Install
Use Python 3.10 or later. Open a terminal in this folder:

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install libraries:
```bash
pip install -r requirements.txt
```

## 2. Prepare your dataset
Place your dataset in this folder and name it `credit_data.csv`.

The target column must be named `credit_risk` and contain `good`/`bad` labels (or numeric 0/1 as documented in the code). All other columns are treated as model input features. Remove names, account numbers, addresses, and other direct identifiers before training.

The included `sample_credit_data.csv` is fictional synthetic data so you can test that the code runs. For your internship submission, use a legitimate public dataset and document its source, license, feature meanings, and target definition. Do not present demo results as real-world performance.

## 3. Train and evaluate
```bash
python train_model.py
```

The script:
1. Splits data into training and test sets.
2. Handles missing numeric and categorical values.
3. Scales numeric columns and one-hot encodes categorical columns.
4. Compares three algorithms using 5-fold cross-validation ROC-AUC on training data.
5. Evaluates the selected model once on the held-out test set.
6. Saves `credit_scoring_model.joblib` and `model_metrics.json`.

## 4. Predict a new record
Edit the `applicant` dictionary in `predict.py` so its keys match the feature columns in your own dataset. Then run:

```bash
python predict.py
```

## 5. Suggested GitHub repository
Name it `CodeAlpha_Credit_Scoring_Model`. Upload the code, README and dataset only if its license permits redistribution. Never upload private customer data, secrets, or personally identifiable information.

## Limitations to discuss in your report
- Results depend on dataset quality, target definition, and class balance.
- A high accuracy score alone does not prove a model is fair or reliable.
- Check precision, recall, F1-score, ROC-AUC, confusion matrix and class balance.
- Test for bias across relevant groups where lawful and appropriate.
- Use human review; never make an automated credit decision from this classroom model.
