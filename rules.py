"""
rules.py
Decision-support rules for the PWD welfare risk dashboard, Rosario,
Agusan del Sur.

Everything here is a transparent, editable business rule - no model code.
The dashboard turns model output (predicted risk of unmet need, cluster
profile, isolation flag) into a ranked OUTREACH list and suggested referrals.

SAFEGUARDS: a score is a reason for outreach and assessment. It is never
grounds to deny, reduce or remove a benefit or an eligibility decision.
Every case needs review by MSWDO / PDAO staff.
"""
import numpy as np
import pandas as pd

DEFAULT_WEIGHTS = {"risk": 0.5, "cluster": 0.3, "isolation": 0.2}
DEFAULT_HIGH_CUTOFF = 0.62
DEFAULT_MEDIUM_CUTOFF = 0.42
DEFAULT_MIN_GROUP = 5

SCREENING_NOTE = (
    "Outreach aid only. A score is a reason for assessment and follow-up, never "
    "grounds to deny, reduce or remove assistance. Every case needs human review "
    "by MSWDO or PDAO staff."
)


# ---------------------------------------------------------------- scoring ---
def isolation_flag(df: pd.DataFrame) -> pd.Series:
    """1 when the person lives alone or has no caregiver AND has a severe
    disability or is aged 60+ (higher exposure if help does not reach them)."""
    alone_or_no_cg = (df["living_arrangement"] == "Lives alone") | (df["caregiver_available"] == 0)
    needs_more = (df["severity"] == "Severe") | (df["age"] >= 60)
    return (alone_or_no_cg & needs_more).astype(int)


def cluster_component(clusters: pd.Series, outcome: pd.Series) -> pd.Series:
    """Cluster component: the cluster's observed unmet-need rate, scaled so
    the highest-rate cluster = 1.0."""
    rate = outcome.groupby(clusters).mean()
    top = rate.max()
    scaled = rate / top if top > 0 else rate * 0.0
    return clusters.map(scaled).astype(float)


def priority_score(risk_prob, cluster_comp, isolation, weights: dict) -> pd.Series:
    """Weighted average of predicted risk, cluster component and isolation
    flag, normalised so the score lies between 0 and 1."""
    w_total = sum(weights.values())
    if w_total <= 0:
        raise ValueError("At least one weight must be above zero.")
    score = (
        weights["risk"] * np.asarray(risk_prob, dtype=float)
        + weights["cluster"] * np.asarray(cluster_comp, dtype=float)
        + weights["isolation"] * np.asarray(isolation, dtype=float)
    ) / w_total
    return pd.Series(score, index=getattr(risk_prob, "index", None))


def priority_level(score: pd.Series, high: float, medium: float) -> pd.Series:
    if medium > high:
        raise ValueError("Medium cut-off cannot exceed the High cut-off.")
    return pd.Series(
        np.select([score >= high, score >= medium], ["High", "Medium"], default="Routine"),
        index=score.index,
    )


# ---------------------------------------------------------------- actions ---
def suggest_action(row: pd.Series) -> str:
    """Rule-based candidate referrals for one registrant (max three)."""
    actions = []
    if row["pwd_id_status"] in ("No ID", "Expired"):
        actions.append("Assist with PWD ID issuance or renewal")
    if row["severity"] == "Severe" and (row["living_arrangement"] == "Lives alone" or row["caregiver_available"] == 0):
        actions.append("Social worker home visit; assess caregiver support")
    if row["assistive_need"] == 1:
        actions.append("Refer for assistive device assessment")
    if row["philhealth_member"] == 0:
        actions.append("Help enroll in PhilHealth")
    if row["employment"] == "Unemployed" and row["income_band"] == "Low":
        actions.append("Refer to livelihood or skills training")
    if 6 <= row["age"] <= 17 and row["education"] == "No schooling":
        actions.append("Refer to school or SPED enrollment support")
    if row["disability_type"] == "Psychosocial":
        actions.append("Link to municipal health office for mental health support")
    if not actions:
        actions.append("Routine monitoring; share information on available programs")
    return "; ".join(actions[:3])


# ----------------------------------------------------------- cluster cards ---
CLUSTER_TRAITS = [
    ("lowinc", lambda s, o: s["pct_low_income"] - o["pct_low_income"] >= 0.10,
     "low household income", "livelihood and cash-assistance referral"),
    ("noid", lambda s, o: s["pct_no_id"] - o["pct_no_id"] >= 0.10,
     "no or expired PWD ID", "ID issuance and renewal drives"),
    ("far", lambda s, o: s["pct_far"] - o["pct_far"] >= 0.15,
     "far from the municipal centre", "outreach days in the barangay"),
    ("severe", lambda s, o: s["pct_severe"] - o["pct_severe"] >= 0.10,
     "severe disability", "home visits and assistive-device assessment"),
    ("senior", lambda s, o: s["pct_senior"] - o["pct_senior"] >= 0.10,
     "older persons", "home-based services and caregiver support"),
    ("nocg", lambda s, o: s["pct_no_caregiver"] - o["pct_no_caregiver"] >= 0.08,
     "no caregiver", "caregiver support and social worker follow-up"),
    ("unemp", lambda s, o: s["pct_unemployed"] - o["pct_unemployed"] >= 0.10,
     "unemployed", "skills training and employment referral"),
]


def _upfirst(text: str) -> str:
    return text[:1].upper() + text[1:]


def describe_cluster(summary: pd.Series, overall: pd.Series) -> dict:
    """Label, plain-language description and suggested response for one
    cluster. `summary`/`overall` need: n, share, unmet_rate, age,
    household_size, pct_low_income, pct_no_id, pct_far, pct_severe,
    pct_senior, pct_no_caregiver, pct_unemployed."""
    hits = [(lab, act) for _, test, lab, act in CLUSTER_TRAITS if test(summary, overall)]
    if hits:
        label = _upfirst(" + ".join(lab for lab, _ in hits[:2]))
        action = "; ".join(act for _, act in hits[:3])
    elif summary["unmet_rate"] <= overall["unmet_rate"]:
        label, action = "Lower-need profile", "routine monitoring and information on programs"
    else:
        label, action = "Mixed profile", "review individual records with MSWDO and PDAO staff"

    desc = (
        f"{int(summary['n'])} registrants ({summary['share']:.0%} of records). "
        f"Unmet-need rate {summary['unmet_rate']:.0%} vs {overall['unmet_rate']:.0%} overall. "
        f"Average age {summary['age']:.0f}; {summary['pct_low_income']:.0%} low income; "
        f"{summary['pct_severe']:.0%} severe disability."
    )
    return {"label": label, "description": desc, "action": _upfirst(action)}


# ------------------------------------------------------------ suppression ---
def suppress_small(df: pd.DataFrame, count_col: str, min_n: int, value_cols: list) -> pd.DataFrame:
    """Blank out values for groups smaller than min_n (small-group suppression)."""
    out = df.copy()
    small = out[count_col] < min_n
    for c in value_cols:
        out[c] = out[c].astype("object")
        out.loc[small, c] = f"suppressed (n<{min_n})"
    return out
