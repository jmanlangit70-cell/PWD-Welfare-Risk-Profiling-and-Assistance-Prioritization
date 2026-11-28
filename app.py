"""
app.py
PWD Welfare Risk Profiling and Assistance Prioritization Dashboard - Rosario,
Agusan del Sur. Capstone Project 1 (BSIS 3A, ADSSU).

Run:  streamlit run app.py

Six required modules (one tab each):
  1 Data Exploration            4 Interpretation and Insights (incl. fairness check)
  2 Data Mining Analysis        5 Decision Support
  3 Interactive Visualization   6 Reporting

The bundled CSV is SYNTHETIC. Nothing shown is a finding about real persons.
A risk score is a reason for outreach, never grounds to remove or deny a benefit.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

import rules

# ------------------------------------------------------------------ config ---
APP_DIR = Path(__file__).parent
DEFAULT_CSV = APP_DIR / "rosario_pwd_registry_clean.csv"

TARGET = "unmet_need_12mo"
REQUIRED_COLUMNS = [
    "record_id", "reg_year", "barangay", "purok", "age", "sex", "disability_type",
    "severity", "education", "employment", "income_band", "household_size",
    "living_arrangement", "caregiver_available", "travel_cat", "pwd_id_status",
    "philhealth_member", "assistive_need", TARGET,
]
YES_NO_COLUMNS = ["caregiver_available", "philhealth_member", "assistive_need", TARGET]
AGE_BINS = [0, 17, 35, 59, 120]
AGE_LABELS = ["0-17", "18-35", "36-59", "60+"]

# Predictors are registry fields known at registration (no label leakage).
EARLY_NUMERIC = ["age", "household_size", "caregiver_available", "philhealth_member", "assistive_need"]
EARLY_CATEGORICAL = ["sex", "disability_type", "severity", "education", "employment",
                     "income_band", "living_arrangement", "travel_cat", "pwd_id_status"]
FEATURE_LABELS = {
    "age": "Age", "household_size": "Household size", "caregiver_available": "Caregiver available",
    "philhealth_member": "PhilHealth member", "assistive_need": "Assistive device need",
    "sex": "Sex", "disability_type": "Disability type", "severity": "Severity",
    "education": "Education", "employment": "Employment", "income_band": "Income band",
    "living_arrangement": "Living arrangement", "travel_cat": "Travel time to municipal centre",
    "pwd_id_status": "PWD ID status",
}
MODEL_NAMES = ["Decision Tree", "Random Forest", "Logistic Regression"]

CLUSTER_NUMERIC = ["age", "household_size", "caregiver_available", "philhealth_member", "assistive_need"]
CLUSTER_CATEGORICAL = ["disability_type", "severity", "income_band", "employment",
                       "travel_cat", "pwd_id_status"]
SEED = 42


# -------------------------------------------------------------------- data ---
@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes | None = None) -> pd.DataFrame:
    """Load the bundled synthetic CSV or an uploaded de-identified CSV."""
    raw = pd.read_csv(io.BytesIO(file_bytes)) if file_bytes else pd.read_csv(DEFAULT_CSV)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError("The file is missing required columns: " + ", ".join(missing))
    df = raw.copy()
    mapping = {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0}
    for c in YES_NO_COLUMNS:
        df[c] = df[c].astype(str).str.strip().str.lower().map(mapping)
        if df[c].isna().any():
            raise ValueError(f"Column '{c}' must contain only Yes/No (or 1/0) values.")
        df[c] = df[c].astype(int)
    if df[REQUIRED_COLUMNS].isna().any().any():
        bad = df[REQUIRED_COLUMNS].columns[df[REQUIRED_COLUMNS].isna().any()].tolist()
        raise ValueError("Missing values found in: " + ", ".join(bad)
                         + ". Clean or impute them first (documented rules).")
    df["age_group"] = pd.cut(df["age"], bins=AGE_BINS, labels=AGE_LABELS).astype(str)
    return df


def yes_no(series: pd.Series) -> pd.Series:
    return series.map({1: "Yes", 0: "No"})


# ------------------------------------------------------------------ models ---
def make_pipeline(name: str, numeric: list, categorical: list) -> Pipeline:
    scaler = StandardScaler() if name == "Logistic Regression" else "passthrough"
    pre = ColumnTransformer(
        [
            ("num", scaler, numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )
    if name == "Decision Tree":
        model = DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=20, class_weight="balanced", random_state=SEED
        )
    elif name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, class_weight="balanced",
            random_state=SEED, n_jobs=-1,
        )
    else:
        model = LogisticRegression(max_iter=2000, class_weight="balanced")
    return Pipeline([("prep", pre), ("model", model)])


@st.cache_data(show_spinner="Training and validating the three classifiers...")
def train_models(df: pd.DataFrame) -> dict:
    """Stratified 5-fold CV on earlier registration years + temporal hold-out on
    the latest year. Also returns out-of-fold risk scores for every record."""
    numeric, categorical = EARLY_NUMERIC, EARLY_CATEGORICAL
    feats = numeric + categorical
    X, y = df[feats], df[TARGET]

    last_year = df["reg_year"].max()
    train = (df["reg_year"] < last_year).to_numpy()
    test = ~train
    if y[train].sum() < 10 or y[test].sum() < 5:
        raise ValueError(
            "Not enough unmet-need cases for validation. Need at least 10 in the "
            "training years and 5 in the latest year."
        )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"recall": "recall", "precision": "precision", "f1": "f1",
               "pr_auc": "average_precision", "roc_auc": "roc_auc"}

    rows, hold_prob, importances = [], {}, {}
    oof = pd.DataFrame(index=df.index)
    tree_rules = ""
    for name in MODEL_NAMES:
        res = cross_validate(make_pipeline(name, numeric, categorical),
                             X[train], y[train], cv=cv, scoring=scoring)
        rows.append({
            "Model": name,
            "CV recall": res["test_recall"].mean(), "CV recall SD": res["test_recall"].std(),
            "CV precision": res["test_precision"].mean(), "CV F1": res["test_f1"].mean(),
            "CV PR-AUC": res["test_pr_auc"].mean(), "CV ROC-AUC": res["test_roc_auc"].mean(),
        })
        pipe = make_pipeline(name, numeric, categorical).fit(X[train], y[train])
        hold_prob[name] = pipe.predict_proba(X[test])[:, 1]
        imp = permutation_importance(
            pipe, X[test], y[test], scoring="average_precision",
            n_repeats=10, random_state=SEED,
        )
        importances[name] = pd.Series(imp.importances_mean, index=feats)
        oof[name] = cross_val_predict(
            make_pipeline(name, numeric, categorical), X, y, cv=cv, method="predict_proba"
        )[:, 1]
        if name == "Decision Tree":
            names = [n.split("__", 1)[1] for n in pipe[:-1].get_feature_names_out()]
            tree_rules = export_text(pipe.named_steps["model"], feature_names=names)

    return {
        "cv_table": pd.DataFrame(rows),
        "hold_y": y[test].to_numpy(),
        "hold_prob": hold_prob,
        "oof": oof,
        "importances": pd.DataFrame(importances),
        "tree_rules": tree_rules,
        "last_year": int(last_year),
        "n_train": int(train.sum()),
        "n_test": int(test.sum()),
        "features": feats,
    }


def metrics_at(y_true, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    return {
        "Recall": recall_score(y_true, pred, zero_division=0),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, prob),
        "PR-AUC": average_precision_score(y_true, prob),
        "Flagged": int(pred.sum()),
    }


def fairness_table(d: pd.DataFrame, col: str, threshold: float, min_n: int) -> pd.DataFrame:
    """Recall and flag rate by group, using out-of-fold scores. Groups below
    the minimum size are dropped. Recall needs at least 3 true cases."""
    rows = []
    for g, sub in d.groupby(col):
        if len(sub) < min_n:
            continue
        flagged = sub["risk_prob"] >= threshold
        pos = int(sub[TARGET].sum())
        recall = float((flagged & (sub[TARGET] == 1)).sum() / pos) if pos >= 3 else np.nan
        rows.append({"group": g, "n": len(sub), "unmet_need_cases": pos,
                     "recall": recall, "flag_rate": float(flagged.mean())})
    return pd.DataFrame(rows)


# -------------------------------------------------------------- clustering ---
def cluster_matrix(df: pd.DataFrame) -> np.ndarray:
    x = pd.get_dummies(df[CLUSTER_NUMERIC + CLUSTER_CATEGORICAL],
                       columns=CLUSTER_CATEGORICAL, dtype=float)
    return StandardScaler().fit_transform(x)


@st.cache_data(show_spinner="Evaluating K-Means for k = 2 to 8...")
def cluster_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    z = cluster_matrix(df)
    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(z)
        rows.append({
            "k": k, "Inertia (elbow)": km.inertia_,
            "Silhouette": silhouette_score(z, km.labels_),
            "Davies-Bouldin": davies_bouldin_score(z, km.labels_),
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Fitting K-Means...")
def fit_clusters(df: pd.DataFrame, k: int):
    """Returns (labels C1..Ck ordered from highest to lowest observed unmet-need
    rate, stability = mean adjusted Rand index across restarts)."""
    z = cluster_matrix(df)
    base = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(z).labels_
    rate = pd.Series(df[TARGET].to_numpy()).groupby(base).mean()
    order = {old: i + 1 for i, old in enumerate(rate.sort_values(ascending=False).index)}
    labels = pd.Series([f"C{order[b]}" for b in base], index=df.index, name="cluster")
    aris = [
        adjusted_rand_score(base, KMeans(n_clusters=k, n_init=10, random_state=s).fit(z).labels_)
        for s in range(1, 5)
    ]
    return labels, float(np.mean(aris))


def cluster_summary(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("cluster").agg(
        n=("record_id", "count"),
        unmet_rate=(TARGET, "mean"),
        age=("age", "mean"),
        household_size=("household_size", "mean"),
        pct_low_income=("income_band", lambda s: (s == "Low").mean()),
        pct_no_id=("pwd_id_status", lambda s: (s != "Valid").mean()),
        pct_far=("travel_cat", lambda s: (s == "Far").mean()),
        pct_severe=("severity", lambda s: (s == "Severe").mean()),
        pct_senior=("age", lambda s: (s >= 60).mean()),
        pct_no_caregiver=("caregiver_available", lambda s: (s == 0).mean()),
        pct_unemployed=("employment", lambda s: (s == "Unemployed").mean()),
    )
    g["share"] = g["n"] / g["n"].sum()
    return g


# ----------------------------------------------------------------- helpers ---
def pct(x: float) -> str:
    return f"{x:.0%}"


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def group_rates(d: pd.DataFrame, by: str, min_n: int) -> pd.DataFrame:
    g = d.groupby(by).agg(
        records=("record_id", "count"),
        unmet_need_rate=(TARGET, "mean"),
        mean_predicted_risk=("risk_prob", "mean"),
        isolated=("isolation", "sum"),
        high_priority=("priority_level", lambda s: int((s == "High").sum())),
    ).reset_index()
    g["suppressed"] = g["records"] < min_n
    return g


# -------------------------------------------------------------------- main ---
def main() -> None:
    st.set_page_config(page_title="PWD Welfare Risk - Rosario", layout="wide")
    st.title("PWD Welfare Risk Profiling and Assistance Prioritization")
    st.caption("Rosario, Agusan del Sur | Capstone Project 1, BSIS 3A, ADSSU | " + rules.SCREENING_NOTE)

    # ---------------- sidebar: data, model and rule settings ----------------
    sb = st.sidebar
    sb.header("Data")
    upload = sb.file_uploader("Optional: de-identified CSV with the same columns", type="csv")
    try:
        df = load_data(upload.getvalue() if upload is not None else None)
    except Exception as exc:
        st.error(f"Could not load the data. {exc}")
        st.stop()
        return
    if upload is None:
        sb.info("Using the bundled SYNTHETIC dataset (not real persons).")

    sb.header("Mining settings")
    k = sb.number_input("Number of profiles (k)", min_value=2, max_value=8, value=4, step=1)
    model_name = sb.selectbox("Model used for priority list", MODEL_NAMES, index=1)

    sb.header("Priority score (set with MSWDO/PDAO)")
    w_risk = sb.slider("Weight: predicted unmet-need risk", 0.0, 1.0, rules.DEFAULT_WEIGHTS["risk"], 0.05)
    w_cluster = sb.slider("Weight: cluster profile", 0.0, 1.0, rules.DEFAULT_WEIGHTS["cluster"], 0.05)
    w_iso = sb.slider("Weight: isolation (alone / no caregiver)", 0.0, 1.0, rules.DEFAULT_WEIGHTS["isolation"], 0.05)
    high_cut = sb.slider("High priority from score", 0.10, 0.90, rules.DEFAULT_HIGH_CUTOFF, 0.01)
    med_cut = sb.slider("Medium priority from score", 0.05, 0.90, rules.DEFAULT_MEDIUM_CUTOFF, 0.01)
    min_n = int(sb.number_input("Minimum group size shown", 1, 30, rules.DEFAULT_MIN_GROUP))

    weights = {"risk": w_risk, "cluster": w_cluster, "isolation": w_iso}
    if sum(weights.values()) <= 0:
        st.error("Set at least one priority weight above zero.")
        st.stop()
        return
    if med_cut > high_cut:
        st.error("The Medium cut-off cannot be above the High cut-off.")
        st.stop()
        return

    # ---------------- mining ----------------
    try:
        res = train_models(df)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
        return
    diag = cluster_diagnostics(df)
    labels, stability = fit_clusters(df, int(k))

    base = df.copy()
    base["cluster"] = labels
    base["risk_prob"] = res["oof"][model_name]
    base["isolation"] = rules.isolation_flag(base)
    base["cluster_component"] = rules.cluster_component(base["cluster"], base[TARGET])
    base["priority_score"] = rules.priority_score(
        base["risk_prob"], base["cluster_component"], base["isolation"], weights
    )
    base["priority_level"] = rules.priority_level(base["priority_score"], high_cut, med_cut)
    base["suggested_action"] = base.apply(rules.suggest_action, axis=1)

    # ---------------- sidebar filters (apply to views, not to models) ----------------
    sb.header("Filters")
    sel_year = sb.multiselect("Registration year", sorted(base["reg_year"].unique()),
                              default=sorted(base["reg_year"].unique()))
    sel_brgy = sb.multiselect("Barangay", sorted(base["barangay"].unique()),
                              default=sorted(base["barangay"].unique()))
    sel_age = sb.multiselect("Age group", AGE_LABELS, default=AGE_LABELS)
    sel_type = sb.multiselect("Disability type", sorted(base["disability_type"].unique()),
                              default=sorted(base["disability_type"].unique()))
    sel_sev = sb.multiselect("Severity", ["Mild", "Moderate", "Severe"],
                             default=["Mild", "Moderate", "Severe"])
    sel_cluster = sb.multiselect("Cluster", sorted(base["cluster"].unique()),
                                 default=sorted(base["cluster"].unique()))
    sb.caption("Models and clusters are trained on all records; filters change what is displayed.")

    mask = (
        base["reg_year"].isin(sel_year) & base["barangay"].isin(sel_brgy)
        & base["age_group"].isin(sel_age) & base["disability_type"].isin(sel_type)
        & base["severity"].isin(sel_sev) & base["cluster"].isin(sel_cluster)
    )
    view = base[mask]
    if view.empty:
        st.warning("No records match the current filters.")
        st.stop()
        return

    tabs = st.tabs([
        "1 Data Exploration", "2 Data Mining Analysis", "3 Interactive Visualization",
        "4 Interpretation and Insights", "5 Decision Support", "6 Reporting",
    ])

    # ============================ 1 DATA EXPLORATION ============================
    with tabs[0]:
        completeness = 1 - df[REQUIRED_COLUMNS].isna().mean().mean()
        c = st.columns(4)
        c[0].metric("Registrants (filtered)", f"{len(view):,}")
        c[1].metric("Completeness", pct(completeness))
        c[2].metric("Unmet-need rate (12 months)", pct(view[TARGET].mean()))
        c[3].metric("Alone or no caregiver, high exposure", f"{int(view['isolation'].sum()):,}")

        st.subheader("Dataset overview")
        shown = view.drop(columns=["age_group"]).copy()
        for col in YES_NO_COLUMNS:
            shown[col] = yes_no(shown[col])
        st.dataframe(shown[[c for c in df.columns if c in shown.columns]].head(50))
        st.caption(f"{len(df):,} records and {df.shape[1] - 1} columns loaded; first 50 filtered rows shown.")

        left, right = st.columns(2)
        with left:
            st.subheader("Summary statistics")
            st.dataframe(view[["age", "household_size"]].describe().round(2))
        with right:
            st.subheader("Missing values per column")
            miss = df[REQUIRED_COLUMNS].isna().sum().reset_index()
            miss.columns = ["column", "missing"]
            if miss["missing"].sum() == 0:
                st.success("No missing values in the required columns.")
            st.plotly_chart(px.bar(miss, x="column", y="missing", title="Missing values"))

        d1, d2, d3 = st.columns(3)
        with d1:
            st.plotly_chart(px.histogram(view, x="disability_type", title="Disability type"))
        with d2:
            st.plotly_chart(px.histogram(view, x="severity",
                                         category_orders={"severity": ["Mild", "Moderate", "Severe"]},
                                         title="Severity"))
        with d3:
            st.plotly_chart(px.histogram(view, x="age_group",
                                         category_orders={"age_group": AGE_LABELS}, title="Age group"))

        per_year = view.groupby(["reg_year", "barangay"]).size().reset_index(name="registrations")
        st.plotly_chart(px.bar(per_year, x="reg_year", y="registrations", color="barangay",
                               title="Registrations per year by barangay"))

    # ============================ 2 DATA MINING ANALYSIS ============================
    with tabs[1]:
        st.subheader("K-Means: choosing the number of profiles")
        e1, e2, e3 = st.columns(3)
        e1.plotly_chart(px.line(diag, x="k", y="Inertia (elbow)", markers=True, title="Elbow"))
        e2.plotly_chart(px.line(diag, x="k", y="Silhouette", markers=True,
                                title="Silhouette (higher is better)"))
        e3.plotly_chart(px.line(diag, x="k", y="Davies-Bouldin", markers=True,
                                title="Davies-Bouldin (lower is better)"))
        best_k = int(diag.loc[diag["Silhouette"].idxmax(), "k"])
        st.info(
            f"Highest silhouette at k = {best_k}. Current k = {int(k)}; mean restart stability "
            f"(adjusted Rand index) = {stability:.2f}. A profile is only valid if it also "
            "makes sense to MSWDO and PDAO staff (Interpretation tab)."
        )

        st.subheader("Classification: Decision Tree vs Random Forest vs Logistic Regression")
        st.caption(
            f"Target: unmet need in the 12 months after registration. Stratified 5-fold "
            f"cross-validation on {res['n_train']:,} records registered before {res['last_year']}, "
            f"then a temporal hold-out on {res['n_test']:,} records from {res['last_year']}. "
            "Primary metric: recall for the unmet-need class. Class weighting is applied in each fold."
        )
        st.dataframe(res["cv_table"].set_index("Model").round(3))

        threshold = st.slider("Decision threshold for the hold-out year", 0.05, 0.95, 0.50, 0.01)
        hold_rows = [{"Model": n, **metrics_at(res["hold_y"], res["hold_prob"][n], threshold)}
                     for n in MODEL_NAMES]
        hold = pd.DataFrame(hold_rows).set_index("Model")
        st.dataframe(hold.round(3))

        long = hold.reset_index().melt(id_vars="Model", value_vars=["Recall", "Precision", "F1", "PR-AUC"])
        st.plotly_chart(px.bar(long, x="variable", y="value", color="Model", barmode="group",
                               title=f"Hold-out comparison at threshold {threshold:.2f}"))

        cm_model = st.selectbox("Confusion matrix for", MODEL_NAMES, index=MODEL_NAMES.index(model_name))
        pred = (res["hold_prob"][cm_model] >= threshold).astype(int)
        cm = confusion_matrix(res["hold_y"], pred, labels=[0, 1])
        fig = go.Figure(go.Heatmap(
            z=cm, x=["Predicted no unmet need", "Predicted unmet need"],
            y=["Actual no unmet need", "Actual unmet need"],
            text=cm, texttemplate="%{text}", colorscale="Blues", showscale=False))
        fig.update_layout(title=f"Confusion matrix - {cm_model}")
        st.plotly_chart(fig)
        st.caption("Missing a person who needs help costs more than an extra check-in, so recall is "
                   "primary. Lowering the threshold flags more people for outreach.")

    # ============================ 3 INTERACTIVE VISUALIZATION ============================
    with tabs[2]:
        st.subheader("Unmet-need rate by barangay")
        by_b = group_rates(view, "barangay", min_n)
        plot_b = by_b[~by_b["suppressed"]].sort_values("unmet_need_rate", ascending=False)
        st.plotly_chart(px.bar(plot_b, x="barangay", y="unmet_need_rate", color="unmet_need_rate",
                               color_continuous_scale="Reds", hover_data=["records"],
                               title="Observed unmet-need rate (groups below the minimum size hidden)"))

        st.subheader("Drill down: barangay to purok to priority list")
        pick = st.selectbox("Choose a barangay", sorted(view["barangay"].unique()))
        sub = view[view["barangay"] == pick]
        by_p = group_rates(sub, "purok", min_n)
        plot_p = by_p[~by_p["suppressed"]]
        if plot_p.empty:
            st.info("All puroks in this selection are below the minimum group size.")
        else:
            st.plotly_chart(px.bar(plot_p, x="purok", y="unmet_need_rate", hover_data=["records"],
                                   title=f"{pick}: unmet-need rate by purok"))
        top = sub.sort_values("priority_score", ascending=False).head(15)
        st.dataframe(top[["record_id", "purok", "age", "disability_type", "severity", "risk_prob",
                          "cluster", "priority_score", "priority_level"]].round(2))

        st.subheader("Unmet-need rate by disability type")
        by_t = group_rates(view, "disability_type", min_n)
        plot_t = by_t[~by_t["suppressed"]].sort_values("unmet_need_rate", ascending=False)
        st.plotly_chart(px.bar(plot_t, x="disability_type", y="unmet_need_rate", hover_data=["records"],
                               title="Observed unmet-need rate by disability type"))

        st.subheader("Comparison between clusters")
        cs = cluster_summary(view).reset_index()
        cc1, cc2 = st.columns(2)
        cc1.plotly_chart(px.bar(cs, x="cluster", y="unmet_rate", hover_data=["n"],
                                title="Unmet-need rate by cluster"))
        melt = cs.melt(id_vars="cluster",
                       value_vars=["pct_low_income", "pct_no_id", "pct_far", "pct_severe", "pct_no_caregiver"])
        cc2.plotly_chart(px.bar(melt, x="cluster", y="value", color="variable", barmode="group",
                                title="Share of registrants with each characteristic"))
        st.plotly_chart(px.scatter(view, x="age", y="household_size", color="cluster",
                                   opacity=0.6, title="Age vs household size by cluster"))

    # ============================ 4 INTERPRETATION ============================
    with tabs[3]:
        st.subheader("Profile cards")
        full_summary = cluster_summary(base)
        overall = cluster_summary(base.assign(cluster="all")).iloc[0]
        cols = st.columns(min(len(full_summary), 4))
        for i, (cid, row) in enumerate(full_summary.iterrows()):
            card = rules.describe_cluster(row, overall)
            with cols[i % len(cols)]:
                st.markdown(f"**{cid}: {card['label']}**")
                st.write(card["description"])
                st.caption("Suggested response: " + card["action"])
        st.caption("Profiles describe groups, not individuals. Review each with MSWDO and PDAO staff.")

        st.subheader("Decision Tree rules (primary interpretable model)")
        st.code(res["tree_rules"], language="text")
        st.caption("Each branch is a screening rule learned from earlier registrations. "
                   "Class 1 = unmet need in the 12 months after registration.")

        st.subheader("Top factors (permutation importance, hold-out year)")
        imp = (res["importances"][model_name].rename(index=FEATURE_LABELS)
               .sort_values().rename_axis("Factor").reset_index(name="Importance"))
        st.plotly_chart(px.bar(imp, x="Importance", y="Factor", orientation="h",
                               title=f"{model_name}: drop in PR-AUC when the factor is shuffled"))

        st.subheader("Fairness check: does the model miss some groups more?")
        st.caption(f"Out-of-fold scores at threshold {threshold:.2f} (set on the Data Mining tab). "
                   "A large gap in recall between groups means the tool reaches some groups less well.")
        for col, label in [("sex", "Sex"), ("disability_type", "Disability type"), ("barangay", "Barangay")]:
            ft = fairness_table(base, col, threshold, min_n)
            if ft.empty:
                st.info(f"No {label.lower()} groups meet the minimum size.")
                continue
            st.plotly_chart(px.bar(ft, x="group", y="recall", hover_data=["n", "unmet_need_cases", "flag_rate"],
                                   title=f"Recall by {label.lower()}"))
            st.dataframe(ft.round(3))
        st.warning("These are associations in past records, not causes. A score is a reason for outreach, "
                   "never grounds to deny, reduce or remove assistance.")

    # ============================ 5 DECISION SUPPORT ============================
    with tabs[4]:
        st.subheader("Prioritized outreach table")
        flagged = view["priority_level"].value_counts()
        k1, k2, k3 = st.columns(3)
        k1.metric("High priority", int(flagged.get("High", 0)))
        k2.metric("Medium priority", int(flagged.get("Medium", 0)))
        k3.metric("Routine", int(flagged.get("Routine", 0)))
        st.caption(
            f"Priority score = {w_risk:.2f} x predicted risk + {w_cluster:.2f} x cluster profile "
            f"+ {w_iso:.2f} x isolation flag (weights normalised). "
            f"High >= {high_cut:.2f}, Medium >= {med_cut:.2f}. Change them in the sidebar. "
            "Class-weighted model scores rank people; they are not calibrated probabilities."
        )
        st.error("HUMAN REVIEW REQUIRED: every case must be assessed by MSWDO or PDAO staff. "
                 "This list is for outreach only, never for removing or denying a benefit.")
        levels = st.multiselect("Show priority levels", ["High", "Medium", "Routine"],
                                default=["High", "Medium"])
        n_rows = int(st.number_input("Maximum rows", 10, 500, 50, step=10))
        table = view[view["priority_level"].isin(levels)].sort_values(
            "priority_score", ascending=False).head(n_rows).copy()
        table["isolation"] = yes_no(table["isolation"])
        table = table.rename(columns={"record_id": "ID", "barangay": "Brgy", "risk_prob": "Risk %"})
        table["Risk %"] = (table["Risk %"] * 100).round(0)
        st.dataframe(table[["ID", "Brgy", "purok", "disability_type", "severity", "Risk %", "cluster",
                            "isolation", "priority_score", "priority_level", "suggested_action"]].round(2))

        st.subheader("High-priority registrants per barangay")
        act = view[view["priority_level"] == "High"].groupby("barangay").size()
        if act.empty:
            st.write("No high-priority records under the current settings.")
        else:
            st.plotly_chart(px.bar(act.reset_index(name="high_priority"), x="barangay",
                                   y="high_priority", title="High-priority registrants per barangay"))

    # ============================ 6 REPORTING ============================
    with tabs[5]:
        st.subheader("Downloadable reports")
        st.caption(f"Groups with fewer than {min_n} records are suppressed in summaries.")

        follow = view[view["priority_level"].isin(["High", "Medium"])].sort_values(
            "priority_score", ascending=False)[
            ["record_id", "barangay", "purok", "priority_level", "suggested_action"]
        ].copy()
        st.download_button("Barangay outreach list (CSV)", csv_bytes(follow),
                           "barangay_outreach_list.csv", "text/csv")

        brgy = group_rates(view, "barangay", min_n)
        brgy_out = rules.suppress_small(
            brgy.drop(columns="suppressed").round(3), "records", min_n,
            ["unmet_need_rate", "mean_predicted_risk", "isolated", "high_priority"])
        st.download_button("Barangay summary (CSV)", csv_bytes(brgy_out), "barangay_summary.csv", "text/csv")

        cl = cluster_summary(base)
        cl_out = cl.reset_index().round(3)
        cl_out["profile"] = [rules.describe_cluster(r, overall)["label"] for _, r in cl.iterrows()]
        cl_out = rules.suppress_small(cl_out, "n", min_n,
                                      [c for c in cl_out.columns if c not in ("cluster", "n", "profile")])
        st.download_button("Cluster report (CSV)", csv_bytes(cl_out), "cluster_report.csv", "text/csv")

        fair_parts = []
        for col in ["sex", "disability_type", "barangay"]:
            ft = fairness_table(base, col, threshold, min_n)
            if not ft.empty:
                ft.insert(0, "dimension", col)
                fair_parts.append(ft)
        if fair_parts:
            st.download_button("Fairness check (CSV)", csv_bytes(pd.concat(fair_parts).round(3)),
                               "fairness_check.csv", "text/csv")

        summary_md = (
            "# PWD Welfare Risk Summary - Rosario, Agusan del Sur\n\n"
            f"- Registrants in view: {len(view)}\n"
            f"- Unmet-need rate (12 months): {view[TARGET].mean():.1%}\n"
            f"- High priority: {int(flagged.get('High', 0))}; Medium: {int(flagged.get('Medium', 0))}\n"
            f"- Model for priority list: {model_name}; clusters (k): {int(k)}\n"
            f"- Hold-out recall at threshold {threshold:.2f} "
            f"({model_name}): {metrics_at(res['hold_y'], res['hold_prob'][model_name], threshold)['Recall']:.2f}\n\n"
            f"_{rules.SCREENING_NOTE}_\n"
        )
        st.download_button("Summary note (Markdown)", summary_md.encode("utf-8"),
                           "summary.md", "text/markdown")
        st.markdown("**Preview: barangay summary**")
        st.dataframe(brgy_out)


main()
