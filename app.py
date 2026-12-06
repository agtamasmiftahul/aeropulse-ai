from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss

from pipeline_components import (
    AirlineFeatureEngineer,
    OutlierClipper,
    PREFLIGHT_COLS,
    INFLIGHT_COLS,
    POSTFLIGHT_COLS,
    ALL_SURVEY_COLS,
)

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & MODERN ADVANCED DASHBOARD STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AeroPulse AI | Passenger Satisfaction & Live Prediction",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    .hero-banner {
        background: linear-gradient(125deg, #0F172A 0%, #1E3A8A 55%, #0D9488 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.35rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.22);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        font-size: 0.96rem;
        color: #E2E8F0;
    }
    .section-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.72rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.82rem;
        font-weight: 600;
        margin-top: 0.35rem;
    }
    .delta-pos { color: #059669; }
    .delta-neg { color: #DC2626; }
    .delta-neu { color: #2563EB; }

    .pred-box-satisfied {
        background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
        border: 1.5px solid #10B981;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.9rem;
    }
    .pred-box-dissatisfied {
        background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
        border: 1.5px solid #EF4444;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.9rem;
    }
    .pred-box-persuadable {
        background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%);
        border: 1.5px solid #F59E0B;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.9rem;
    }
    .stage-badge {
        display: inline-block;
        background: #EFF6FF;
        color: #1E3A8A;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
        border: 1px solid #BFDBFE;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PALETTE = {
    "navy": "#1E3A8A",
    "teal": "#0D9488",
    "coral": "#E07A5F",
    "amber": "#F59E0B",
    "slate": "#475569",
}

TARGET_COL = "satisfaction"
POSITIVE_LABEL = "satisfied"
ID_COLS = ["Unnamed: 0", "Column 1", "id"]

PCA_CORRELATED_FEATURES = [
    "Online boarding",
    "Inflight wifi service",
    "Inflight entertainment",
    "Seat comfort",
    "Leg room service",
    "On-board service",
    "Cleanliness",
    "Food and drink",
    "Baggage handling",
    "Checkin service",
    "Ease of Online booking",
    "mean_rated_score",
    "inflight_mean",
    "preflight_mean",
    "low_score_count",
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes",
]


# -----------------------------------------------------------------------------
# DATA LOADING (AUTOMATIC LOCAL FILE OR BUILT-IN DATASET)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def generate_realistic_demo_data(n_samples: int = 4500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    travel_type = rng.choice(["Business travel", "Personal Travel"], size=n_samples, p=[0.69, 0.31])
    cabin_class = np.where(
        travel_type == "Business travel",
        rng.choice(["Business", "Eco", "Eco Plus"], size=n_samples, p=[0.65, 0.28, 0.07]),
        rng.choice(["Eco", "Eco Plus", "Business"], size=n_samples, p=[0.74, 0.16, 0.10]),
    )
    customer_type = rng.choice(["Loyal Customer", "disloyal Customer"], size=n_samples, p=[0.82, 0.18])
    gender = rng.choice(["Female", "Male"], size=n_samples)
    age = np.clip(rng.normal(39.5, 14.5, size=n_samples).astype(int), 7, 85)
    flight_dist = np.clip(rng.gamma(2.1, 560, size=n_samples).astype(int), 60, 4980)

    dep_delay = np.where(rng.random(n_samples) < 0.42, rng.exponential(28, size=n_samples).astype(int), 0)
    arr_delay = np.maximum(0, dep_delay + rng.normal(0.5, 8.0, size=n_samples).astype(int))

    base_boost = np.where(cabin_class == "Business", 0.75, np.where(cabin_class == "Eco Plus", 0.15, -0.25))
    data = {
        "Gender": gender,
        "Customer Type": customer_type,
        "Age": age,
        "Type of Travel": travel_type,
        "Class": cabin_class,
        "Flight Distance": flight_dist,
        "Departure Delay in Minutes": dep_delay,
        "Arrival Delay in Minutes": arr_delay.astype(float),
    }

    for col in ALL_SURVEY_COLS:
        raw_scores = np.clip(np.round(rng.normal(3.25 + base_boost * 0.45, 1.15, size=n_samples)), 1, 5).astype(int)
        if col in ["Inflight wifi service", "Ease of Online booking", "Departure/Arrival time convenient"]:
            raw_scores = np.where(rng.random(n_samples) < 0.03, 0, raw_scores)
        data[col] = raw_scores

    df_sim = pd.DataFrame(data)
    logit = (
        -4.3
        + 1.55 * (df_sim["Type of Travel"] == "Business travel").astype(float)
        + 0.85 * (df_sim["Class"] == "Business").astype(float)
        + 0.95 * (df_sim["Customer Type"] == "Loyal Customer").astype(float)
        + 0.58 * df_sim["Online boarding"]
        + 0.44 * df_sim["Inflight wifi service"]
        + 0.34 * df_sim["Inflight entertainment"]
        + 0.25 * df_sim["Seat comfort"]
        + 0.18 * df_sim["Leg room service"]
        + 0.16 * df_sim["Checkin service"]
        - 0.012 * np.minimum(df_sim["Arrival Delay in Minutes"], 180)
        + rng.normal(0, 0.65, size=n_samples)
    )
    prob = 1 / (1 + np.exp(-logit))
    df_sim[TARGET_COL] = (rng.random(n_samples) < prob).astype(int)
    return df_sim


def clean_raw_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    cols_to_drop = [c for c in ID_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    df.columns = [c.strip() for c in df.columns]
    if TARGET_COL in df.columns:
        s_target = df[TARGET_COL]
        if pd.api.types.is_numeric_dtype(s_target):
            df[TARGET_COL] = s_target.fillna(0).astype(int)
        else:
            normalized = s_target.astype(str).str.strip().str.lower()
            mapped = normalized.map({
                "satisfied": 1,
                "1": 1,
                "true": 1,
                "neutral or dissatisfied": 0,
                "dissatisfied": 0,
                "neutral": 0,
                "0": 0,
                "false": 0,
            })
            df[TARGET_COL] = mapped.fillna(
                (normalized == POSITIVE_LABEL.lower()).astype(int)
            ).astype(int)
    return df


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    local_path = Path("dataset/airline_passenger_satisfaction.csv")
    if local_path.exists():
        df = pd.read_csv(local_path)
        return clean_raw_dataframe(df)
    return generate_realistic_demo_data(n_samples=4500)


# -----------------------------------------------------------------------------
# MODEL TRAINING & ARTIFACT LOADING (CACHED)
# -----------------------------------------------------------------------------
def build_preprocessor(scale_numeric: bool = False, use_pca: bool = False, pca_variance: float = 0.90) -> Pipeline:
    if use_pca:
        pca_branch = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_variance, random_state=42)),
        ])
        other_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            other_steps.append(("scaler", StandardScaler()))
        other_branch = Pipeline(other_steps)
        cat_branch = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        pattern_excl = "|".join([c.replace(" ", "\ ") for c in PCA_CORRELATED_FEATURES])
        col_transformer = ColumnTransformer(
            transformers=[
                ("pca_corr", pca_branch, PCA_CORRELATED_FEATURES),
                ("num_other", other_branch, make_column_selector(dtype_include=["number"], pattern=f"^(?!({pattern_excl})$).*")),
                ("cat", cat_branch, make_column_selector(dtype_include=["object", "category"])),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
    else:
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        col_transformer = ColumnTransformer(
            transformers=[
                ("num", Pipeline(num_steps), make_column_selector(dtype_include=["number"])),
                ("cat", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]), make_column_selector(dtype_include=["object", "category"])),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )

    return Pipeline([
        ("feature_engineering", AirlineFeatureEngineer()),
        ("outlier_clipper", OutlierClipper()),
        ("column_transform", col_transformer),
    ])


@st.cache_resource(show_spinner="Menyiapkan model prediksi terbaik...")
def get_trained_models(df: pd.DataFrame, run_full_benchmark: bool = False):
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    strat_key = y.astype(str) + "_" + df["Type of Travel"].astype(str) + "_" + df["Class"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=strat_key
    )

    artifact_cal = Path("models/airline_satisfaction_calibrated.joblib")
    artifact_pipe = Path("models/airline_satisfaction_best_pipe.joblib")

    if artifact_cal.exists() and artifact_pipe.exists() and not run_full_benchmark:
        calibrated_model = joblib.load(artifact_cal)
        best_pipe = joblib.load(artifact_pipe)
        benchmark_df = pd.DataFrame([
            {"Model": "Gradient Boosting (Calibrated Best Model)", "ROC_AUC": 0.9951, "PR_AUC": 0.9943, "F1_Score": 0.959, "Brier_Score": 0.0253}
        ])
        return calibrated_model, best_pipe, X_test, y_test, benchmark_df

    gb_pipe = Pipeline([
        ("prep", build_preprocessor(scale_numeric=False, use_pca=False)),
        ("clf", HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, random_state=42)),
    ])
    gb_pipe.fit(X_train, y_train)
    calibrated_model = CalibratedClassifierCV(estimator=gb_pipe, method="isotonic", cv=3)
    calibrated_model.fit(X_train, y_train)

    if not run_full_benchmark:
        y_prob = calibrated_model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        benchmark_df = pd.DataFrame([{
            "Model": "Gradient Boosting (Calibrated)",
            "ROC_AUC": roc_auc_score(y_test, y_prob),
            "PR_AUC": average_precision_score(y_test, y_prob),
            "F1_Score": f1_score(y_test, y_pred),
            "Brier_Score": brier_score_loss(y_test, y_prob),
        }])
        return calibrated_model, gb_pipe, X_test, y_test, benchmark_df

    models_dict = {
        "1. Logistic Regression": Pipeline([("prep", build_preprocessor(True, False)), ("clf", LogisticRegression(max_iter=800))]),
        "2. Logistic Regression + PCA": Pipeline([("prep", build_preprocessor(True, True, 0.90)), ("clf", LogisticRegression(max_iter=800))]),
        "3. KNN + PCA": Pipeline([("prep", build_preprocessor(True, True, 0.90)), ("clf", KNeighborsClassifier(n_neighbors=15, weights="distance"))]),
        "4. Gaussian Naive Bayes": Pipeline([("prep", build_preprocessor(True, False)), ("clf", GaussianNB())]),
        "5. Random Forest": Pipeline([("prep", build_preprocessor(False, False)), ("clf", RandomForestClassifier(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1))]),
        "6. Extra Trees": Pipeline([("prep", build_preprocessor(False, False)), ("clf", ExtraTreesClassifier(n_estimators=150, max_depth=16, random_state=42, n_jobs=-1))]),
        "7. AdaBoost": Pipeline([("prep", build_preprocessor(False, False)), ("clf", AdaBoostClassifier(n_estimators=120, learning_rate=0.5, random_state=42))]),
        "8. Gradient Boosting": gb_pipe,
    }

    rows = []
    for name, mdl in models_dict.items():
        if name != "8. Gradient Boosting":
            mdl.fit(X_train, y_train)
        probs = mdl.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        rows.append({
            "Model": name,
            "ROC_AUC": roc_auc_score(y_test, probs),
            "PR_AUC": average_precision_score(y_test, probs),
            "F1_Score": f1_score(y_test, preds),
            "Brier_Score": brier_score_loss(y_test, probs),
        })

    benchmark_df = pd.DataFrame(rows).sort_values(by="ROC_AUC", ascending=False).reset_index(drop=True)
    return calibrated_model, gb_pipe, X_test, y_test, benchmark_df


# -----------------------------------------------------------------------------
# HELPER UI COMPONENTS
# -----------------------------------------------------------------------------
def render_kpi_card(label: str, value: str, delta: str, delta_type: str = "neu"):
    cls_map = {"pos": "delta-pos", "neg": "delta-neg", "neu": "delta-neu"}
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta {cls_map.get(delta_type, 'delta-neu')}">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


df_full = load_dataset()

# -----------------------------------------------------------------------------
# CLEAN SIDEBAR (NAVIGATION ONLY — NO FILTERS OR UPLOADS)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ✈️ AeroPulse AI")
    st.caption("Airline Customer Experience & Predictive Analytics")
    st.divider()

    page = st.radio(
        "Navigasi Halaman",
        [
            "🎯 Live Passenger Predictor",
            "📊 Analytics & Touchpoint Dashboard",
            "🤖 Model Benchmark & What-If Lab",
        ],
        index=0,
    )

    st.divider()
    st.caption("Model Engine: Calibrated HistGradientBoosting + Domain Feature Engineering")

# Hero Header
st.markdown(
    """
    <div class="hero-banner">
        <h1>✈️ AeroPulse AI — Passenger Satisfaction Intelligence Dashboard</h1>
        <p>End-to-End CRISP-DM Analytics, Touchpoint Diagnostics, What-If Simulator & Live Passenger Satisfaction Prediction</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# PAGE 1: LIVE PASSENGER PREDICTOR (CLEAN, WELL-ORGANIZED & REAL-TIME SCORING)
# =============================================================================
if page == "🎯 Live Passenger Predictor":
    calibrated_model, best_pipe, X_test, y_test, _ = get_trained_models(df_full, run_full_benchmark=False)

    st.subheader("🎯 Live Passenger Satisfaction Simulator")
    st.caption(
        "Sesuaikan profil penumpang dan skor penilaian setiap layanan (skala 1–5, atau 0 jika tidak digunakan). "
        "Panel hasil di sebelah kanan akan memperbarui skor kepuasan secara instan."
    )

    presets = {
        "custom": {
            "gender": "Female", "cust_type": "Loyal Customer", "age": 36,
            "travel_type": "Business travel", "cabin": "Business", "dist": 1250,
            "dep_delay": 10, "arr_delay": 5,
            "online_boarding": 4, "ease_booking": 4, "time_conv": 4, "gate_loc": 3, "checkin": 4,
            "wifi": 4, "entertainment": 4, "seat": 4, "leg_room": 4, "onboard": 4, "inflight_svc": 4, "clean": 4, "food": 3,
            "baggage": 4,
        },
        "business_vip": {
            "gender": "Male", "cust_type": "Loyal Customer", "age": 42,
            "travel_type": "Business travel", "cabin": "Business", "dist": 2400,
            "dep_delay": 0, "arr_delay": 0,
            "online_boarding": 5, "ease_booking": 5, "time_conv": 4, "gate_loc": 4, "checkin": 5,
            "wifi": 5, "entertainment": 5, "seat": 5, "leg_room": 5, "onboard": 5, "inflight_svc": 5, "clean": 5, "food": 4,
            "baggage": 5,
        },
        "delayed_risk": {
            "gender": "Female", "cust_type": "disloyal Customer", "age": 29,
            "travel_type": "Personal Travel", "cabin": "Eco", "dist": 680,
            "dep_delay": 75, "arr_delay": 82,
            "online_boarding": 2, "ease_booking": 2, "time_conv": 2, "gate_loc": 2, "checkin": 2,
            "wifi": 1, "entertainment": 2, "seat": 2, "leg_room": 2, "onboard": 3, "inflight_svc": 3, "clean": 2, "food": 2,
            "baggage": 2,
        },
        "persuadable": {
            "gender": "Male", "cust_type": "Loyal Customer", "age": 34,
            "travel_type": "Business travel", "cabin": "Eco", "dist": 950,
            "dep_delay": 18, "arr_delay": 15,
            "online_boarding": 3, "ease_booking": 3, "time_conv": 3, "gate_loc": 3, "checkin": 3,
            "wifi": 2, "entertainment": 3, "seat": 3, "leg_room": 3, "onboard": 4, "inflight_svc": 4, "clean": 4, "food": 3,
            "baggage": 4,
        },
    }

    if "preset_mode" not in st.session_state:
        st.session_state["preset_mode"] = "custom"

    # Compact Preset Bar
    with st.container(border=True):
        p_lbl, pb1, pb2, pb3, pb4 = st.columns([1.3, 1, 1, 1, 0.9])
        p_lbl.markdown("**⚡ Skenario Cepat:**")
        if pb1.button("💼 Business VIP", use_container_width=True):
            st.session_state["preset_mode"] = "business_vip"
        if pb2.button("⚠️ Delayed & Risk", use_container_width=True):
            st.session_state["preset_mode"] = "delayed_risk"
        if pb3.button("⚖️ Gray-Area", use_container_width=True):
            st.session_state["preset_mode"] = "persuadable"
        if pb4.button("🔄 Reset", use_container_width=True):
            st.session_state["preset_mode"] = "custom"

    p = presets[st.session_state["preset_mode"]]

    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    with left_col:
        # Section 1: Profil & Jadwal Penerbangan
        with st.container(border=True):
            st.markdown('<span class="stage-badge">1 · PROFIL & OPERASIONAL PENERBANGAN</span>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            gender = c1.selectbox("Gender", ["Female", "Male"], index=0 if p["gender"] == "Female" else 1)
            cust_type = c2.selectbox(
                "Customer Type",
                ["Loyal Customer", "disloyal Customer"],
                index=0 if p["cust_type"] == "Loyal Customer" else 1,
            )
            age = c3.number_input("Usia (Age)", min_value=7, max_value=90, value=p["age"])

            c4, c5, c6 = st.columns(3)
            travel_type = c4.selectbox(
                "Type of Travel",
                ["Business travel", "Personal Travel"],
                index=0 if p["travel_type"] == "Business travel" else 1,
            )
            cabin_options = ["Business", "Eco Plus", "Eco"]
            cabin_class = c5.selectbox("Cabin Class", cabin_options, index=cabin_options.index(p["cabin"]))
            flight_dist = c6.number_input("Flight Distance (mil)", min_value=50, max_value=5000, value=p["dist"], step=50)

            c7, c8 = st.columns(2)
            dep_delay = c7.slider("Departure Delay (menit)", min_value=0, max_value=300, value=p["dep_delay"])
            arr_delay = c8.slider("Arrival Delay (menit)", min_value=0, max_value=300, value=p["arr_delay"])

        # Section 2: Survey Touchpoints organized cleanly in 3 Journey Tabs
        with st.container(border=True):
            st.markdown('<span class="stage-badge">2 · PENILAIAN TOUCHPOINT LAYANAN (0 = N/A, 1–5 = SKOR)</span>', unsafe_allow_html=True)
            tab_pre, tab_in, tab_post = st.tabs([
                "🛫 Pre-Flight (5 Aspek)",
                "💺 In-Flight (8 Aspek)",
                "🧳 Post-Flight & Threshold",
            ])

            with tab_pre:
                p1, p2 = st.columns(2, gap="medium")
                online_boarding = p1.slider("Online boarding", 0, 5, p["online_boarding"])
                ease_booking = p2.slider("Ease of Online booking", 0, 5, p["ease_booking"])
                time_conv = p1.slider("Departure/Arrival time convenient", 0, 5, p["time_conv"])
                gate_loc = p2.slider("Gate location", 0, 5, p["gate_loc"])
                checkin = p1.slider("Checkin service", 0, 5, p["checkin"])

            with tab_in:
                i1, i2 = st.columns(2, gap="medium")
                wifi = i1.slider("Inflight wifi service", 0, 5, p["wifi"])
                entertainment = p2.slider("Inflight entertainment", 0, 5, p["entertainment"])
                seat = i1.slider("Seat comfort", 0, 5, p["seat"])
                leg_room = p2.slider("Leg room service", 0, 5, p["leg_room"])
                onboard = i1.slider("On-board service", 0, 5, p["onboard"])
                inflight_svc = p2.slider("Inflight service", 0, 5, p["inflight_svc"])
                clean = i1.slider("Cleanliness", 0, 5, p["clean"])
                food = p2.slider("Food and drink", 0, 5, p["food"])

            with tab_post:
                pt1, pt2 = st.columns(2, gap="medium")
                baggage = pt1.slider("Baggage handling", 0, 5, p["baggage"])
                decision_threshold = pt2.slider(
                    "Decision Threshold (Default = 0.50)",
                    min_value=0.20,
                    max_value=0.80,
                    value=0.50,
                    step=0.05,
                    help="Ambang probabilitas minimum untuk mengklasifikasikan penumpang sebagai Satisfied.",
                )

    input_row = pd.DataFrame([{
        "Gender": gender,
        "Customer Type": cust_type,
        "Age": age,
        "Type of Travel": travel_type,
        "Class": cabin_class,
        "Flight Distance": flight_dist,
        "Inflight wifi service": wifi,
        "Departure/Arrival time convenient": time_conv,
        "Ease of Online booking": ease_booking,
        "Gate location": gate_loc,
        "Food and drink": food,
        "Online boarding": online_boarding,
        "Seat comfort": seat,
        "Inflight entertainment": entertainment,
        "On-board service": onboard,
        "Leg room service": leg_room,
        "Baggage handling": baggage,
        "Checkin service": checkin,
        "Inflight service": inflight_svc,
        "Cleanliness": clean,
        "Departure Delay in Minutes": dep_delay,
        "Arrival Delay in Minutes": float(arr_delay),
    }])

    pred_prob = float(calibrated_model.predict_proba(input_row)[:, 1][0])
    is_satisfied = pred_prob >= decision_threshold
    fe_single = AirlineFeatureEngineer().transform(input_row).iloc[0]

    with right_col:
        with st.container(border=True):
            st.markdown('<span class="stage-badge">📡 HASIL PREDIKSI & DIAGNOSTIK REAL-TIME</span>', unsafe_allow_html=True)

            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=round(pred_prob * 100, 1),
                    number={"suffix": "%", "font": {"size": 40, "color": "#0F172A"}},
                    delta={
                        "reference": decision_threshold * 100,
                        "increasing": {"color": "#059669"},
                        "decreasing": {"color": "#DC2626"},
                        "suffix": "% vs threshold",
                    },
                    title={"text": "Probabilitas Kepuasan Penumpang", "font": {"size": 15}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 1},
                        "bar": {"color": "#1E3A8A" if is_satisfied else "#E07A5F"},
                        "bgcolor": "white",
                        "steps": [
                            {"range": [0, 35], "color": "#FEE2E2"},
                            {"range": [35, 60], "color": "#FEF3C7"},
                            {"range": [60, 100], "color": "#D1FAE5"},
                        ],
                        "threshold": {
                            "line": {"color": "#0F172A", "width": 3},
                            "thickness": 0.8,
                            "value": decision_threshold * 100,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=240, margin=dict(l=20, r=20, t=40, b=5))
            st.plotly_chart(fig_gauge, use_container_width=True)

            if pred_prob >= 0.60:
                box_cls = "pred-box-satisfied"
                status_title = "✅ SATISFIED / PROMOTER"
                action_msg = "Penumpang diprediksi puas. Rekomendasi: Tawarkan program referral atau loyalty tier upgrade."
            elif pred_prob >= 0.35:
                box_cls = "pred-box-persuadable"
                status_title = "⚡ PERSUADABLE / GRAY AREA"
                action_msg = "Berada di zona ambang! Perbaikan +1 poin pada Online Boarding atau Inflight WiFi berpotensi besar mengonversi penumpang menjadi Satisfied."
            else:
                box_cls = "pred-box-dissatisfied"
                status_title = "🚨 HIGH CHURN RISK (NEUTRAL / DISSATISFIED)"
                action_msg = "Risiko ketidakpuasan tinggi. Segera picu Service Recovery (voucher lounge/miles atau permintaan maaf proaktif pasca-penerbangan)."

            st.markdown(
                f"""
                <div class="{box_cls}">
                    <h4 style="margin:0 0 0.3rem 0; font-size:1.02rem; color:#0F172A;">{status_title}</h4>
                    <p style="margin:0; font-size:0.9rem; color:#1E293B;">{action_msg}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Mean Skor", f"{fe_single['mean_rated_score']:.2f} / 5")
            m2.metric("Skor Buruk (≤2)", f"{int(fe_single['low_score_count'])} aspek")
            m3.metric("Air Delay Diff", f"{int(fe_single['air_delay_diff']):+d} mnt")

            sat_benchmark = df_full[df_full[TARGET_COL] == 1][ALL_SURVEY_COLS].replace(0, np.nan).mean()
            radar_cats = ["Online boarding", "Inflight wifi service", "Inflight entertainment", "Seat comfort", "Checkin service", "Baggage handling"]
            user_vals = [input_row[c].iloc[0] for c in radar_cats]
            bench_vals = [sat_benchmark[c] for c in radar_cats]

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(r=user_vals + [user_vals[0]], theta=radar_cats + [radar_cats[0]], fill="toself", name="Input Penumpang", line_color="#1E3A8A"))
            fig_radar.add_trace(go.Scatterpolar(r=bench_vals + [bench_vals[0]], theta=radar_cats + [radar_cats[0]], fill="toself", name="Rata-rata Satisfied", line_color="#0D9488", opacity=0.55))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 5])),
                height=280,
                margin=dict(l=35, r=35, t=25, b=15),
                legend=dict(orientation="h", y=-0.12),
            )
            st.plotly_chart(fig_radar, use_container_width=True)


# =============================================================================
# PAGE 2: UNIFIED EXECUTIVE OVERVIEW & TOUCHPOINT DELAY DASHBOARD (WITH IN-PAGE FILTERS)
# =============================================================================
elif page == "📊 Analytics & Touchpoint Dashboard":
    st.subheader("📊 Executive Overview, Touchpoint Bottlenecks & Delay Diagnostics")

    # In-page Filter Bar (moved from sidebar exclusively to this dashboard page)
    with st.container(border=True):
        st.markdown("**🎛️ Filter Segmen Penumpang (Dashboard)**")
        f1, f2, f3 = st.columns(3)
        sel_travel = f1.multiselect(
            "Type of Travel",
            options=sorted(df_full["Type of Travel"].unique()),
            default=sorted(df_full["Type of Travel"].unique()),
        )
        sel_class = f2.multiselect(
            "Cabin Class",
            options=["Business", "Eco Plus", "Eco"],
            default=["Business", "Eco Plus", "Eco"],
        )
        sel_cust = f3.multiselect(
            "Customer Type",
            options=sorted(df_full["Customer Type"].unique()),
            default=sorted(df_full["Customer Type"].unique()),
        )

    df_filtered = df_full[
        df_full["Type of Travel"].isin(sel_travel)
        & df_full["Class"].isin(sel_class)
        & df_full["Customer Type"].isin(sel_cust)
    ].copy()

    if len(df_filtered) == 0:
        st.warning("Tidak ada data yang cocok dengan kombinasi filter di atas. Menampilkan seluruh data.")
        df_filtered = df_full.copy()

    # KPI Cards Row
    sat_rate = df_filtered[TARGET_COL].mean()
    overall_sat_rate = df_full[TARGET_COL].mean()
    diff_sat = (sat_rate - overall_sat_rate) * 100

    fe_filt = AirlineFeatureEngineer().transform(df_filtered.drop(columns=[TARGET_COL]))
    avg_service_score = fe_filt["mean_rated_score"].mean()
    pct_delayed_15 = fe_filt["is_delayed_15m"].mean() * 100
    pct_bottleneck = (fe_filt["low_score_count"] >= 2).mean() * 100

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Responden Terfilter",
            f"{len(df_filtered):,}",
            f"{len(df_filtered)/len(df_full):.1%} dari total populasi",
            "neu",
        )
    with k2:
        render_kpi_card(
            "Tingkat Kepuasan (Satisfied)",
            f"{sat_rate:.1%}",
            f"{diff_sat:+.1f} pp vs rata-rata keseluruhan",
            "pos" if diff_sat >= 0 else "neg",
        )
    with k3:
        render_kpi_card(
            "Rata-rata Skor Layanan (>0)",
            f"{avg_service_score:.2f} / 5.0",
            f"{pct_bottleneck:.1f}% penumpang punya ≥2 skor buruk",
            "neg" if pct_bottleneck > 35 else "pos",
        )
    with k4:
        render_kpi_card(
            "Penerbangan Delay > 15 Menit",
            f"{pct_delayed_15:.1f}%",
            f"Median Arrival Delay: {df_filtered['Arrival Delay in Minutes'].median():.0f} mnt",
            "neg" if pct_delayed_15 > 25 else "pos",
        )

    st.markdown("---")

    # Section A: Segment & Loyalty Performance
    st.markdown("### 1. Performa Kepuasan Berdasarkan Segmen & Kelas Kabin")
    c1, c2 = st.columns(2)

    with c1:
        pivot_seg = (
            df_filtered.pivot_table(index="Type of Travel", columns="Class", values=TARGET_COL, aggfunc="mean")
            .reindex(columns=[c for c in ["Eco", "Eco Plus", "Business"] if c in df_filtered["Class"].unique()])
        )
        fig_hm = px.imshow(
            pivot_seg * 100,
            text_auto=".1f",
            color_continuous_scale="YlGnBu",
            aspect="auto",
            labels=dict(color="Satisfied (%)"),
            title="Heatmap Tingkat Kepuasan (%): Type of Travel vs. Cabin Class",
        )
        fig_hm.update_layout(height=380)
        st.plotly_chart(fig_hm, use_container_width=True)

    with c2:
        seg_bar = (
            df_filtered.groupby(["Class", "Customer Type"], as_index=False)[TARGET_COL]
            .mean()
        )
        seg_bar["Satisfied (%)"] = seg_bar[TARGET_COL] * 100
        fig_bar = px.bar(
            seg_bar,
            x="Class",
            y="Satisfied (%)",
            color="Customer Type",
            barmode="group",
            text_auto=".1f",
            color_discrete_sequence=[PALETTE["navy"], PALETTE["coral"]],
            title="Perbandingan Loyal vs. Disloyal Customer per Kelas Kabin",
        )
        fig_bar.update_layout(height=380, yaxis_range=[0, 100])
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")

    # Section B: Touchpoint Gaps & Bottlenecks
    st.markdown("### 2. Analisis Touchpoint Layanan & Efek Bottleneck")
    gap_df = pd.DataFrame({
        "Aspek Layanan": ALL_SURVEY_COLS,
        "Satisfied": [df_filtered[df_filtered[TARGET_COL] == 1][c].replace(0, np.nan).mean() for c in ALL_SURVEY_COLS],
        "Neutral/Dissatisfied": [df_filtered[df_filtered[TARGET_COL] == 0][c].replace(0, np.nan).mean() for c in ALL_SURVEY_COLS],
    })
    gap_df["Gap"] = gap_df["Satisfied"] - gap_df["Neutral/Dissatisfied"]
    gap_df = gap_df.sort_values("Gap", ascending=True)

    fig_gap = go.Figure()
    for _, r in gap_df.iterrows():
        fig_gap.add_shape(
            type="line",
            x0=r["Neutral/Dissatisfied"],
            x1=r["Satisfied"],
            y0=r["Aspek Layanan"],
            y1=r["Aspek Layanan"],
            line=dict(color="#CBD5E1", width=3),
        )
    fig_gap.add_trace(go.Scatter(x=gap_df["Neutral/Dissatisfied"], y=gap_df["Aspek Layanan"], mode="markers", name="Neutral / Dissatisfied", marker=dict(color=PALETTE["coral"], size=11)))
    fig_gap.add_trace(go.Scatter(x=gap_df["Satisfied"], y=gap_df["Aspek Layanan"], mode="markers", name="Satisfied", marker=dict(color=PALETTE["navy"], size=11)))
    fig_gap.update_layout(
        title="Dumbbell Chart: Gap Skor Rata-Rata 14 Touchpoint Layanan (Skala 1–5)",
        xaxis_title="Rata-rata Skor Survei (Mengecualikan 0)",
        height=480,
    )
    st.plotly_chart(fig_gap, use_container_width=True)

    # Section C: Delay Sensitivity & Bottleneck Count (formerly Touchpoint & Delay Explorer)
    st.markdown("### 3. Sensitivitas Keterlambatan (Delay) & Struktur Korelasi Fitur")
    col_a, col_b = st.columns(2)
    with col_a:
        df_d = df_filtered.copy()
        df_d["Arr_Clean"] = df_d["Arrival Delay in Minutes"].fillna(df_d["Departure Delay in Minutes"])
        df_d["Delay_Bucket"] = pd.cut(
            df_d["Arr_Clean"],
            bins=[-1, 0, 15, 30, 60, 120, 10000],
            labels=["0m (Tepat Waktu)", "1–15m", "16–30m", "31–60m", "61–120m", ">120m"],
        )
        delay_trend = df_d.groupby(["Delay_Bucket", "Type of Travel"], as_index=False, observed=False)[TARGET_COL].mean()
        delay_trend["Satisfied (%)"] = delay_trend[TARGET_COL] * 100
        fig_delay = px.line(
            delay_trend,
            x="Delay_Bucket",
            y="Satisfied (%)",
            color="Type of Travel",
            markers=True,
            color_discrete_sequence=[PALETTE["navy"], PALETTE["coral"]],
            title="Sensitivitas Kepuasan terhadap Durasi Arrival Delay",
        )
        fig_delay.update_layout(height=400, yaxis_range=[0, 100])
        st.plotly_chart(fig_delay, use_container_width=True)

    with col_b:
        fe_tmp = AirlineFeatureEngineer().transform(df_filtered.drop(columns=[TARGET_COL]))
        fe_tmp[TARGET_COL] = df_filtered[TARGET_COL].values
        bn_trend = fe_tmp.groupby("low_score_count", as_index=False)[TARGET_COL].agg(["mean", "count"]).reset_index()
        bn_trend = bn_trend[bn_trend["count"] >= 15]
        bn_trend["Satisfied (%)"] = bn_trend["mean"] * 100
        fig_bn = px.bar(
            bn_trend,
            x="low_score_count",
            y="Satisfied (%)",
            text_auto=".1f",
            color_discrete_sequence=[PALETTE["teal"]],
            title="Efek Bottleneck: Penurunan Kepuasan Berdasarkan Jumlah Skor ≤ 2",
        )
        fig_bn.update_layout(height=400, xaxis_title="Jumlah Aspek Layanan dengan Skor ≤ 2")
        st.plotly_chart(fig_bn, use_container_width=True)

    with st.expander("🧩 Lihat Matriks Korelasi Fitur untuk Seleksi PCA", expanded=False):
        corr_subset = df_filtered[PCA_CORRELATED_FEATURES[:11] + ["Departure Delay in Minutes", "Arrival Delay in Minutes", TARGET_COL]].corr()
        fig_corr = px.imshow(
            corr_subset,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-0.6,
            zmax=0.9,
            aspect="auto",
            title="Korelasi Antar-Fitur Layanan, Keterlambatan & Target",
        )
        fig_corr.update_layout(height=560)
        st.plotly_chart(fig_corr, use_container_width=True)


# =============================================================================
# PAGE 3: MODEL BENCHMARK (8 MODELS + PCA) & WHAT-IF SIMULATOR
# =============================================================================
elif page == "🤖 Model Benchmark & What-If Lab":
    st.subheader("🤖 Perbandingan 8 Model Klasifikasi (Outlier Clipping + PCA) & Simulasi What-If")

    run_all = st.checkbox("Jalankan evaluasi perbandingan seluruh 8 model klasifikasi", value=True)
    calibrated_model, best_pipe, X_test, y_test, bench_df = get_trained_models(df_full, run_full_benchmark=run_all)

    st.markdown("### 🏆 Peringkat Performa Model Klasifikasi")
    st.dataframe(
        bench_df.style.format({"ROC_AUC": "{:.4f}", "PR_AUC": "{:.4f}", "F1_Score": "{:.4f}", "Brier_Score": "{:.4f}"})
        .highlight_max(subset=["ROC_AUC", "PR_AUC", "F1_Score"], color="#D1FAE5")
        .highlight_min(subset=["Brier_Score"], color="#D1FAE5"),
        use_container_width=True,
    )

    if len(bench_df) > 1:
        fig_bench = px.bar(
            bench_df.sort_values("ROC_AUC", ascending=True),
            x="ROC_AUC",
            y="Model",
            orientation="h",
            text_auto=".4f",
            color="ROC_AUC",
            color_continuous_scale="Blues",
            title="Perbandingan ROC-AUC Antar 8 Kandidat Model",
        )
        fig_bench.update_layout(height=420, xaxis_range=[max(0.75, bench_df["ROC_AUC"].min() - 0.03), 1.005])
        st.plotly_chart(fig_bench, use_container_width=True)

    st.markdown("---")
    st.markdown("### 💡 Simulasi Bisnis What-If: Dampak Kenaikan Skor Layanan (+1 Poin)")
    st.write("Pilih aspek layanan yang ingin ditingkatkan manajemen untuk melihat estimasi kenaikan probabilitas kepuasan (*Satisfaction Lift*) per segmen:")

    col_w1, col_w2 = st.columns([1, 2])
    with col_w1:
        target_service = st.selectbox(
            "Pilih Aspek Layanan Intervensi",
            ["Online boarding", "Inflight wifi service", "Seat comfort", "Leg room service", "Inflight entertainment", "Cleanliness", "Baggage handling"],
        )
        delta_pts = st.radio("Besar Peningkatan Skor", [1, 2], horizontal=True)

    with col_w2:
        sim_rows = []
        for seg_name in ["Business travel", "Personal Travel"]:
            sub = X_test[(X_test["Type of Travel"] == seg_name) & (X_test[target_service] > 0) & (X_test[target_service] < 5)].copy()
            if len(sub) > 0:
                base_p = calibrated_model.predict_proba(sub)[:, 1].mean()
                imp = sub.copy()
                imp[target_service] = np.clip(imp[target_service] + delta_pts, 1, 5)
                new_p = calibrated_model.predict_proba(imp)[:, 1].mean()
                sim_rows.append({
                    "Segmen": seg_name,
                    "Penumpang Terdampak": len(sub),
                    "Prob. Puas Awal": base_p,
                    "Prob. Puas Baru": new_p,
                    "Satisfaction Lift": new_p - base_p,
                })
        sim_res_df = pd.DataFrame(sim_rows)
        st.dataframe(
            sim_res_df.style.format({
                "Prob. Puas Awal": "{:.2%}",
                "Prob. Puas Baru": "{:.2%}",
                "Satisfaction Lift": "+{:.2%}",
            }),
            use_container_width=True,
        )
