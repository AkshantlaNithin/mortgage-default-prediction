import csv
import random
from pathlib import Path

random.seed(37)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

N = 10_000
occupations = ["Salaried", "Self-employed", "Government", "Business", "Retired"]
ownership = ["Own", "Rent", "Mortgage"]

applications_path = DATA / "mortgage_applications.csv"
repayment_path = DATA / "repayment_history.csv"

with applications_path.open("w", newline="", encoding="utf-8") as f_app, \
     repayment_path.open("w", newline="", encoding="utf-8") as f_rep:

    app_fields = [
        "loan_id", "age", "income", "credit_score", "employment_years",
        "occupation", "home_ownership", "loan_amount", "interest_rate", "loan_term"
    ]
    rep_fields = ["loan_id", "missed_payments", "days_past_due", "default"]

    app_writer = csv.DictWriter(f_app, fieldnames=app_fields)
    rep_writer = csv.DictWriter(f_rep, fieldnames=rep_fields)
    app_writer.writeheader()
    rep_writer.writeheader()

    for i in range(1, N + 1):
        loan_id = f"LN{i:06d}"
        age = random.randint(22, 70)
        income = max(18000, min(250000, random.gauss(78000, 32000)))
        credit_score = int(max(300, min(850, random.gauss(690, 65))))
        employment_years = round(random.uniform(0, max(1, age - 18)), 1)
        occupation = random.choices(
            occupations, weights=[42, 22, 16, 15, 5], k=1
        )[0]
        home_ownership = random.choices(
            ownership, weights=[25, 35, 40], k=1
        )[0]
        loan_amount = round(random.uniform(60000, 650000), 2)
        interest_rate = round(random.uniform(3.0, 11.5), 2)
        loan_term = random.choice([10, 15, 20, 25, 30])

        # Create a plausible synthetic outcome. These fields are for label
        # construction only and are intentionally NOT model predictors.
        risk = (
            -2.25
            + (700 - credit_score) / 95
            + (loan_amount / max(income, 1) - 3.5) * 0.42
            + (interest_rate - 6.0) * 0.16
            + (1.0 if home_ownership == "Rent" else 0.0)
            + (0.45 if occupation == "Self-employed" else 0.0)
            - (employment_years / 30) * 0.35
        )
        probability = 1 / (1 + pow(2.718281828, -risk))
        default = 1 if random.random() < probability else 0

        missed_payments = (
            random.randint(2, 8) if default else random.choices([0, 1], [0.88, 0.12])[0]
        )
        days_past_due = (
            random.randint(30, 180) if default else (random.randint(1, 20) if missed_payments else 0)
        )

        # Inject missing application values for the data-cleaning task.
        income_value = "" if random.random() < 0.07 else round(income, 2)
        credit_value = "" if random.random() < 0.10 else credit_score

        app_writer.writerow({
            "loan_id": loan_id,
            "age": age,
            "income": income_value,
            "credit_score": credit_value,
            "employment_years": employment_years,
            "occupation": occupation,
            "home_ownership": home_ownership,
            "loan_amount": loan_amount,
            "interest_rate": interest_rate,
            "loan_term": loan_term
        })
        rep_writer.writerow({
            "loan_id": loan_id,
            "missed_payments": missed_payments,
            "days_past_due": days_past_due,
            "default": default
        })

print(f"Generated {N:,} synthetic records.")
print(f"Applications: {applications_path}")
print(f"Repayment history: {repayment_path}")
