"""
Telco Customer Churn: interactive risk scorer and retention campaign simulator.

Run locally:  streamlit run app.py
"""
import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(APP_DIR, "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
# Same dataset, published by IBM - used when the CSV is not in data/
FALLBACK_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
                "master/data/Telco-Customer-Churn.csv")
GITHUB_URL = "https://github.com/Abiyad-Islam/Telco-Customer-Churn-Prediction-Retention-Strategy"
RANDOM_STATE = 42
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

st.set_page_config(page_title="Telco Churn Risk Scorer", page_icon="📉", layout="wide")


# --------------------------------------------------------------------------- data & model
@st.cache_data(show_spinner="Loading customer data...")
def load_data():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        try:
            df = pd.read_csv(FALLBACK_URL)
        except Exception:
            st.error("Customer data not found. Add `WA_Fn-UseC_-Telco-Customer-Churn.csv` "
                     "from Kaggle to the `data/` folder of the repository.")
            st.stop()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})
    return df.drop(columns="customerID")


@st.cache_resource
def train_model(df):
    """Same pipeline and split as the notebook, so results match."""
    X, y = df.drop(columns="Churn"), df["Churn"]
    cat_cols = [c for c in X.columns if c not in NUM_COLS]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols),
    ])
    model = Pipeline([("prep", preprocess),
                      ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    model.fit(X_train, y_train)

    test_proba = model.predict_proba(X_test)[:, 1]
    all_proba = model.predict_proba(X)[:, 1]
    ranked = pd.DataFrame({"actual": y_test.values, "score": test_proba}).sort_values("score", ascending=False)
    return {
        "model": model,
        "auc": roc_auc_score(y_test, test_proba),
        "ranked_test": ranked.reset_index(drop=True),
        "high_cut": float(np.quantile(all_proba, 0.8)),   # top 20% of customers = High risk
        "low_cut": float(np.quantile(all_proba, 0.5)),    # bottom 50% = Low risk
    }


def explain(model, customer):
    """Per-feature contribution to the log-odds of churn (coefficient × transformed value)."""
    prep, lr = model.named_steps["prep"], model.named_steps["model"]
    values = prep.transform(customer)[0]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    contrib = pd.Series(values * lr.coef_[0], index=names)
    return contrib[contrib.abs() > 1e-9].sort_values()


df = load_data()
art = train_model(df)
model, ranked = art["model"], art["ranked_test"]


def options(col):
    return sorted(df[col].unique().tolist())


# --------------------------------------------------------------------------- header
st.title("📉 Telco Customer Churn: Risk Scorer & Campaign Simulator")
st.caption(f"Logistic regression trained on 7,043 customers (Kaggle / IBM sample data) · "
           f"test ROC-AUC {art['auc']:.3f} · [Full analysis on GitHub]({GITHUB_URL})")

tab_score, tab_sim, tab_about = st.tabs(["🔍 Score a customer", "💰 Campaign simulator", "ℹ️ About"])

# --------------------------------------------------------------------------- tab 1: score
with tab_score:
    left, right = st.columns([1, 1.2], gap="large")

    with left:
        st.subheader("Customer profile")
        c1, c2 = st.columns(2)
        tenure = c1.slider("Tenure (months)", 0, 72, 6)
        monthly = c2.number_input("Monthly charges ($)", 18.0, 120.0, 85.0, step=1.0)
        contract = c1.selectbox("Contract", options("Contract"))
        internet = c2.selectbox("Internet service", options("InternetService"), index=1)
        payment = c1.selectbox("Payment method", options("PaymentMethod"), index=2)
        senior = c2.selectbox("Senior citizen", ["No", "Yes"])

        has_internet = internet != "No"
        addon_opts = ["No", "Yes"] if has_internet else ["No internet service"]
        tech = c1.selectbox("Tech support", addon_opts)
        security = c2.selectbox("Online security", addon_opts)

        with st.expander("More details"):
            d1, d2 = st.columns(2)
            gender = d1.selectbox("Gender", options("gender"))
            partner = d2.selectbox("Partner", ["No", "Yes"])
            dependents = d1.selectbox("Dependents", ["No", "Yes"])
            paperless = d2.selectbox("Paperless billing", ["Yes", "No"])
            phone = d1.selectbox("Phone service", ["Yes", "No"])
            lines = d2.selectbox("Multiple lines", ["No", "Yes"] if phone == "Yes" else ["No phone service"])
            backup = d1.selectbox("Online backup", addon_opts)
            protection = d2.selectbox("Device protection", addon_opts)
            tv = d1.selectbox("Streaming TV", addon_opts)
            movies = d2.selectbox("Streaming movies", addon_opts)

    customer = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": lines, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": protection,
        "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": monthly * tenure,
    }])

    proba = float(model.predict_proba(customer)[0, 1])
    if proba >= art["high_cut"]:
        band, colour = "High", "🔴"
    elif proba >= art["low_cut"]:
        band, colour = "Medium", "🟠"
    else:
        band, colour = "Low", "🟢"

    with right:
        st.subheader("Prediction")
        m1, m2 = st.columns(2)
        m1.metric("Churn probability", f"{proba:.0%}")
        m2.metric("Risk band", f"{colour} {band}")
        st.progress(min(proba, 1.0))
        st.caption("Risk bands: High = top 20% of all customers by score, Low = bottom 50%.")

        contrib = explain(model, customer)

        def label(name):
            if name in NUM_COLS:
                return f"{name}: {customer.at[0, name]:,.0f}"
            return name.replace("_", ": ", 1)

        st.markdown("**What drives this score**")
        r1, r2 = st.columns(2)
        r1.markdown("⬆️ *Raises risk*")
        for name, v in contrib[contrib > 0].sort_values(ascending=False).head(5).items():
            r1.write(f"• {label(name)}")
        r2.markdown("⬇️ *Lowers risk*")
        for name, v in contrib[contrib < 0].head(5).items():
            r2.write(f"• {label(name)}")

        if band != "Low":
            st.markdown("**Suggested retention actions**")
            actions = []
            if contract == "Month-to-month":
                actions.append("Offer a discount to move to a 12- or 24-month contract")
            if tenure <= 12:
                actions.append("Enrol in the first-year onboarding programme")
            if tech == "No" or security == "No":
                actions.append("Offer a free trial of tech support / online security")
            if payment == "Electronic check":
                actions.append("Incentivise a switch to automatic payment")
            for a in actions or ["Proactive check-in call from the retention team"]:
                st.write(f"✅ {a}")

# --------------------------------------------------------------------------- tab 2: simulator
with tab_sim:
    st.subheader("Retention campaign simulator")
    st.write(f"Customers in the held-out test set ({len(ranked):,}) are ranked by predicted risk. "
             "Choose how many to target and the campaign assumptions to see the expected return.")

    s1, s2, s3, s4 = st.columns(4)
    share = s1.slider("Share of customers targeted", 5, 100, 20, step=5, format="%d%%") / 100
    offer_cost = s2.slider("Offer cost per customer ($)", 0, 150, 50, step=5)
    cust_value = s3.slider("Value of a retained customer ($)", 100, 2000, 500, step=50)
    success = s4.slider("Churners retained by offer", 5, 80, 30, step=5, format="%d%%") / 100

    def net_benefit(p):
        n = int(len(ranked) * p)
        return ranked["actual"].head(n).sum() * success * cust_value - n * offer_cost

    n_target = int(len(ranked) * share)
    reached = ranked["actual"].head(n_target).sum()
    total_churners = ranked["actual"].sum()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers contacted", f"{n_target:,}")
    k2.metric("Churners reached", f"{reached / total_churners:.0%}",
              f"{(reached / total_churners) / share:.1f}× vs random", delta_color="off")
    k3.metric("Campaign cost", f"${n_target * offer_cost:,.0f}")
    k4.metric("Net benefit", f"${net_benefit(share):,.0f}")

    grid = np.round(np.arange(0.05, 1.0001, 0.05), 2)
    curve = pd.DataFrame({"Share targeted (%)": (grid * 100).astype(int),
                          "Net benefit ($)": [net_benefit(p) for p in grid]}).set_index("Share targeted (%)")
    best = curve["Net benefit ($)"].idxmax()
    st.line_chart(curve, height=320)
    st.info(f"Under these assumptions, net benefit peaks at **${curve.loc[best].iloc[0]:,.0f}** "
            f"when targeting the top **{best}%** of customers.")

# --------------------------------------------------------------------------- tab 3: about
with tab_about:
    st.markdown(f"""
**Business question.** Which customers are likely to leave, why, and is a targeted retention campaign worth it?

**Data.** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers of a fictional telecom provider (IBM sample data).

**Model.** Logistic regression in a scikit-learn pipeline (scaling + one-hot encoding). It was chosen over Random Forest and Gradient Boosting because it performed as well in 5-fold cross-validation and is fully interpretable.

**Caveats.** Scores show statistical association, not causation. Campaign figures depend on the assumptions you set. The data is a public sample, not a real company's customer base.

**Full analysis, code and write-up:** [{GITHUB_URL}]({GITHUB_URL})
""")
