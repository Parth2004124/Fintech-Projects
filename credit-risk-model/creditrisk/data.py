"""Loading the UCI Statlog (German Credit) data.

The CSV in ``data/german_credit.csv`` is the 1,000-row UCI dataset with its
coded values (A11, A12, ...) already replaced by the text labels from the UCI
documentation. See ``data/SOURCE.md`` for provenance and licence.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "german_credit.csv"
DATA_SHA256 = "2c0bae00275c028fc853a1ea72cc7a68002c3f6876c41300c5c948711540c8c6"

TARGET = "creditability"

# Columns left out of every model on purpose.
# - personal_status_and_sex mixes sex with marital status; scoring on it would be
#   discriminatory and is the kind of variable a lender's fair-lending review removes.
# - foreign_worker is a nationality proxy and is 96% one value anyway.
EXCLUDED = ("personal_status_and_sex", "foreign_worker")

# Columns the UCI documentation describes as integers but that really are
# ordered categories (1 to 4 codes). They are binned like any number.
NUMERIC = (
    "duration_in_month",
    "credit_amount",
    "installment_rate_in_percentage_of_disposable_income",
    "present_residence_since",
    "age_in_years",
    "number_of_existing_credits_at_this_bank",
    "number_of_people_being_liable_to_provide_maintenance_for",
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_german(path: Path | str = DATA_PATH, verify: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Return features and target, where target is 1 for a bad loan and 0 for good."""
    path = Path(path)
    if verify and path == DATA_PATH:
        digest = file_sha256(path)
        if digest != DATA_SHA256:
            raise ValueError(f"{path} does not match the recorded checksum ({digest}).")
    df = pd.read_csv(path)
    if TARGET not in df:
        raise ValueError(f"Expected a '{TARGET}' column in {path}.")
    labels = set(df[TARGET].unique())
    if labels != {"good", "bad"}:
        raise ValueError(f"Unexpected target labels: {sorted(labels)}")
    y = (df[TARGET] == "bad").astype(int).rename("bad")
    X = df.drop(columns=[TARGET, *EXCLUDED])
    for col in X.columns:
        if col in NUMERIC:
            X[col] = pd.to_numeric(X[col])
        else:
            X[col] = X[col].astype(str)
    return X, y
