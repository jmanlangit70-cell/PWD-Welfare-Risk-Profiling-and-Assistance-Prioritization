# PWD Welfare Risk Profiling and Assistance Prioritization Dashboard

**Rosario, Agusan del Sur** | Capstone Project 1 | BSIS 3A, Agusan del Sur State University

Interactive Streamlit dashboard that uses **K-Means clustering** and **classification**
(Decision Tree, Random Forest, Logistic Regression) to profile persons with disability (PWDs)
in the municipal registry and rank them for welfare outreach.

> **The bundled data is SYNTHETIC.** No row is a real person, and nothing the dashboard shows
> is a finding about Rosario. It exists so the system can be built, demonstrated and tested
> before the MSWDO/PDAO releases real de-identified records.
>
> **A score is a reason for outreach and assessment. It must never be used to deny, reduce
> or remove a benefit or to decide eligibility.** Every case needs review by MSWDO or PDAO staff.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit dashboard, with the six required modules as tabs |
| `rules.py` | Editable decision rules: priority score, levels, suggested referrals, profile cards, small-group suppression |
| `generate_data.py` | Rebuilds the synthetic CSV (`python generate_data.py --n 1000 --seed 42`) |
| `rosario_pwd_registry_clean.csv` | Clean synthetic registry: 1,000 records, 2020-2025, no missing values |
| `requirements.txt` | Python packages |
| `README.md` | This file |

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## The six required modules

1. **Data Exploration** - overview, summary statistics, missing-value chart, distributions, registrations per year by barangay
2. **Data Mining Analysis** - K-Means elbow / silhouette / Davies-Bouldin; model comparison (recall, precision, F1, PR-AUC, ROC-AUC); confusion matrix; threshold slider
3. **Interactive Visualization** - sidebar filters (year, barangay, age group, disability type, severity, cluster); cluster comparison; drill-down barangay -> purok -> priority list
4. **Interpretation and Insights** - plain-language profile cards, decision-tree rules, permutation importance, **fairness check** (recall by sex, disability type and barangay)
5. **Decision Support** - prioritized outreach table with editable weights, suggested referrals, and a human-review banner
6. **Reporting** - downloads: barangay outreach list, barangay summary, cluster report, fairness check, summary note (small groups suppressed)

## How the methods follow the proposal

- **Target:** `unmet_need_12mo` = a registrant with a recorded need received **no** program assistance in the 12 months after registration (defined with MSWDO/PDAO).
- **No label leakage:** predictors are registry fields known at registration (age, sex, disability type, severity, education, employment, income band, household size, living arrangement, caregiver, travel time, PWD ID status, PhilHealth, assistive-device need). `programs_received_12mo` is outcome-side and never used as a predictor. Barangay is not a predictor.
- **Validation:** stratified 5-fold cross-validation on earlier years plus a temporal hold-out on the latest registration year. Priority-list scores are out-of-fold, so nobody is scored by a model that saw their own outcome.
- **Fairness:** recall and flag rate are reported by sex, disability type and barangay; large gaps mean the tool reaches some groups less well.
- **Priority score:** `weights x (predicted risk, cluster profile, isolation flag)`, normalised to 0-1. Defaults 0.5 / 0.3 / 0.2, adjustable and meant to be agreed with the offices.
- **Imbalance:** class weighting inside the models. SMOTE ("if needed" in the proposal) is not included; add it with `imblearn.pipeline.Pipeline` inside training folds if recall is too low on real data.

## Switching to real data

1. Complete the proposal's data acquisition plan: adviser endorsement, request letter, Data Sharing Agreement (Data Privacy Act of 2012, RA 10173), office-side de-identification, ethics review.
2. Produce a CSV with the same columns as `rosario_pwd_registry_clean.csv`. Required columns: `record_id, reg_year, barangay, purok, age, sex, disability_type, severity, education, employment, income_band, household_size, living_arrangement, caregiver_available, travel_cat, pwd_id_status, philhealth_member, assistive_need, unmet_need_12mo`. Yes/No columns: `caregiver_available, philhealth_member, assistive_need, unmet_need_12mo`. Do not use the literal text `None` as a category (pandas reads it as missing); the synthetic file uses `No ID`.
3. Use the sidebar uploader or replace the bundled CSV. Run it **locally or on an approved LGU/university server**.

Disability is sensitive personal information. **Never commit real data to GitHub and never deploy real data to Streamlit Community Cloud.** Community Cloud is for the synthetic demo only.

## Known limits

- Barangay names are placeholders (`Brgy A` ... `Brgy J`); the risk patterns were built into the generator, so the models rediscovering them says nothing about Rosario.
- The hold-out year has about 190 records, so metrics are noisy. Cluster restart stability is moderate (about 0.5), so treat profiles as a starting point for discussion with staff.
- Disability categories and severity are as recorded in the registry; the study does not re-assess anyone.
