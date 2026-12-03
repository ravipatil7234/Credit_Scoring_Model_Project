"""
Use the trained model for one new applicant.

Run:
    python predict.py

Edit the applicant dictionary below to test different values.
"""

from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "credit_scoring_model.joblib"

# Change these example values to match the columns in your dataset.
applicant = {
    "age": 30,
    "annual_income": 600000,
    "loan_amount": 150000,
    "loan_duration_months": 24,
    "employment_years": 4,
    "existing_loans": 1,
    "payment_history": "good",
    "debt_to_income": 0.25
}


def main():
    if not MODEL_FILE.exists():
        raise FileNotFoundError("Model not found. Run 'python train_model.py' first.")

    model = joblib.load(MODEL_FILE)
    input_data = pd.DataFrame([applicant])

    # The model requires exactly the same feature names and compatible data
    # types that were used during training.
    prediction = int(model.predict(input_data)[0])
    probability_good = float(model.predict_proba(input_data)[0][1])

    label = "GOOD CREDIT RISK (lower estimated risk)" if prediction == 1 else "BAD CREDIT RISK (higher estimated risk)"
    print("\nPrediction:", label)
    print(f"Model-estimated probability of 'good' class: {probability_good:.1%}")
    print("\nThis output is for learning only. Do not use it to approve or reject real applicants.")


if __name__ == "__main__":
    main()
