"""
generate_data.py
Creates a SYNTHETIC, de-identified PWD registry dataset for the Rosario
welfare risk profiling and assistance prioritization dashboard
(Capstone Project 1, PWD proposal).

IMPORTANT
- Every row is artificial. Nothing here is real data about persons with
  disability and no finding from this file may be reported about Rosario.
- Barangay names are placeholders ("Brgy A" ... "Brgy J"). Replace them with
  real barangay names when real, de-identified PDAO/MSWDO data is released.
- The schema matches Section 5 of the proposal, so a real extract with the
  same columns can be dropped into the dashboard unchanged.

Target: unmet_need_12mo = "Yes" when a registrant with a recorded need
received NO program assistance in the 12 months after registration.
Predictors are registry fields known at registration only.

Usage:
    python generate_data.py                 # 1000 records, seed 42
    python generate_data.py --n 1200 --seed 7
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT_FILE = Path(__file__).parent / "rosario_pwd_registry_clean.csv"
BARANGAYS = [f"Brgy {c}" for c in "ABCDEFGHIJ"]
YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
TARGET_UNMET_RATE = 0.30
# Multiplies the built-in risk effects so the demo models have something to learn.
SIGNAL_STRENGTH = 1.5

DISABILITY_TYPES = ["Physical", "Visual", "Hearing", "Speech", "Intellectual",
                    "Psychosocial", "Chronic illness", "Multiple"]
DISABILITY_P = [0.27, 0.12, 0.11, 0.05, 0.13, 0.10, 0.14, 0.08]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    remote = dict(zip(BARANGAYS, np.linspace(0.05, 0.95, len(BARANGAYS))))
    size_w = rng.dirichlet(np.full(len(BARANGAYS), 6.0))
    barangay = rng.choice(BARANGAYS, size=n, p=size_w)
    rem = np.array([remote[b] for b in barangay])
    purok = np.array([f"Purok {rng.integers(1, 5)}" for _ in range(n)])
    year = rng.choice(YEARS, size=n, p=[0.15, 0.15, 0.16, 0.17, 0.18, 0.19])

    # Person characteristics
    age = np.clip(np.round(rng.normal(41, 20, n)), 3, 90).astype(int)
    sex = rng.choice(["Female", "Male"], size=n, p=[0.48, 0.52])
    dtype = rng.choice(DISABILITY_TYPES, size=n, p=DISABILITY_P)
    p_severe = (0.20 + 0.15 * np.isin(dtype, ["Intellectual", "Multiple"])
                + 0.003 * np.clip(age - 50, 0, None))
    u = rng.random(n)
    severity = np.where(u < p_severe, "Severe",
                        np.where(u < p_severe + 0.40, "Moderate", "Mild"))

    # Education (adults) and schooling for minors
    edu_u = rng.random(n)
    p_none = 0.10 + 0.15 * (severity == "Severe") + 0.10 * rem + 0.003 * np.clip(age - 60, 0, None)
    education = np.where(edu_u < p_none, "No schooling",
                 np.where(edu_u < p_none + 0.35, "Elementary",
                 np.where(edu_u < p_none + 0.62, "High school", "College or vocational")))

    working_age = (age >= 18) & (age <= 59)
    p_employed = np.clip(0.55 - 0.25 * (severity == "Severe") - 0.10 * (severity == "Moderate")
                         - 0.12 * (education == "No schooling") + 0.08 * (education == "College or vocational"), 0.03, 0.9)
    employment = np.where(~working_age, "Not of working age",
                          np.where(rng.random(n) < p_employed, "Employed or self-employed", "Unemployed"))

    p_low = np.clip(0.42 + 0.20 * rem + 0.10 * (employment == "Unemployed")
                    + 0.06 * (education == "No schooling"), 0.05, 0.92)
    iu = rng.random(n)
    income_band = np.where(iu < p_low, "Low",
                    np.where(iu < p_low + 0.9 * (1 - p_low) * 0.62, "Lower-middle", "Middle or higher"))
    household_size = np.clip(rng.poisson(3.6, n) + 1, 1, 10)

    lives_alone = (rng.random(n) < 0.04 + 0.12 * (age >= 65) + 0.02 * (household_size == 1))
    household_size = np.where(lives_alone, 1, np.maximum(household_size, 2))
    living = np.where(lives_alone, "Lives alone", "With family")
    p_caregiver = np.where(lives_alone, 0.12, 0.88 - 0.10 * (severity == "Severe") * 0)
    caregiver = (rng.random(n) < p_caregiver).astype(int)

    travel = np.where(rem < 0.33, "Near", np.where(rem < 0.66, "Moderate", "Far"))
    flip = rng.random(n) < 0.10
    travel = np.where(flip & (travel != "Moderate"), "Moderate", travel)

    iu2 = rng.random(n)
    p_none_id = 0.10 + 0.25 * rem + 0.05 * (education == "No schooling")
    pwd_id = np.where(iu2 < p_none_id, "No ID",
              np.where(iu2 < p_none_id + 0.12, "Expired", "Valid"))
    philhealth = (rng.random(n) < 0.80 - 0.25 * rem - 0.05 * (income_band == "Low")).astype(int)
    assistive_need = (rng.random(n) < np.where(np.isin(dtype, ["Physical", "Visual", "Hearing", "Multiple"]), 0.45, 0.10)).astype(int)

    # Latent risk of unmet need (outcome observed 12 months after registration)
    def logit(intercept):
        effects = (
            0.9 * (income_band == "Low") + 0.3 * (income_band == "Lower-middle")
            + 0.6 * (severity == "Severe")
            + 0.7 * (pwd_id == "No ID") + 0.4 * (pwd_id == "Expired")
            + 0.6 * (travel == "Far") + 0.2 * (travel == "Moderate")
            + 0.4 * (employment == "Unemployed")
            + 0.5 * (living == "Lives alone") + 0.5 * (caregiver == 0)
            + 0.4 * (philhealth == 0)
            + 0.4 * (education == "No schooling")
            + 0.4 * (age >= 65)
            + 0.3 * np.isin(dtype, ["Psychosocial", "Intellectual"])
            + 0.3 * (assistive_need == 1)
            - 0.5
        )
        return intercept + SIGNAL_STRENGTH * effects

    noise = rng.normal(0, 0.4, n)
    lo, hi = -10.0, 4.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if _sigmoid(logit(mid) + noise).mean() > TARGET_UNMET_RATE:
            hi = mid
        else:
            lo = mid
    p_risk = _sigmoid(logit((lo + hi) / 2) + noise)
    unmet = (rng.random(n) < p_risk).astype(int)

    # Outcome-side field: number of programs received in the 12 months
    programs = np.where(unmet == 1, 0, np.clip(rng.poisson(1.4, n) + 1, 1, 4))

    df = pd.DataFrame(
        {
            "reg_year": year,
            "barangay": barangay,
            "purok": purok,
            "age": age,
            "sex": sex,
            "disability_type": dtype,
            "severity": severity,
            "education": education,
            "employment": employment,
            "income_band": income_band,
            "household_size": household_size,
            "living_arrangement": living,
            "caregiver_available": np.where(caregiver == 1, "Yes", "No"),
            "travel_cat": travel,
            "pwd_id_status": pwd_id,
            "philhealth_member": np.where(philhealth == 1, "Yes", "No"),
            "assistive_need": np.where(assistive_need == 1, "Yes", "No"),
            "programs_received_12mo": programs,
            "unmet_need_12mo": np.where(unmet == 1, "Yes", "No"),
        }
    )
    df = df.sort_values(["reg_year", "barangay"], kind="stable").reset_index(drop=True)
    df.insert(0, "record_id", [f"P-{i:04d}" for i in range(1, len(df) + 1)])
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000, help="number of records")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=OUT_FILE)
    args = ap.parse_args()

    df = generate(args.n, args.seed)
    assert df.isna().sum().sum() == 0, "clean file must have no missing values"
    assert df["record_id"].is_unique
    df.to_csv(args.out, index=False)
    rate = (df["unmet_need_12mo"] == "Yes").mean()
    print(f"Wrote {len(df)} synthetic records to {args.out}")
    print(f"Unmet-need rate: {rate:.1%}")


if __name__ == "__main__":
    main()
