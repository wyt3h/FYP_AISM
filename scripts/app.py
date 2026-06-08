import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.express as px
import plotly.graph_objects as go

# ── Machine Learning ──────────────────────────────────────
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="AI Sustainability Dashboard | MMU FYP",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styles
st.markdown("""
<style>
.stTabs [data-baseweb="tab"] p {
    font-size: 18px;
    font-weight: bold;
}
.main {
    background-color: #ffffff;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER 
# =========================================================
st.title("Artificial Intelligence In Sustainability Marketing")
st.subheader("🌿 Net Sustainability Impact (NSI) Evaluation Engine")
st.caption(
    "Final Year Project | " "Faculty of Information Science & Technology (FIST), Multimedia University (MMU) | " 
    "Bachelor of Information Technology (Hons) Business Intelligence & Analytics"
)
st.caption("Student: Teh Wei Yun | Student ID: 1211112194 ")
st.write("---")

# =========================================================
# DATA PATH
# =========================================================
base_path = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.abspath(os.path.join(base_path, "..", "data", "data.csv"))

# =========================================================
# DATA LOADING (with caching & error handling)
# =========================================================
@st.cache_data(show_spinner="Loading dataset...")
def load_and_clean_data():
    try:
        df = pd.read_csv(data_path)
        df.columns = df.columns.str.strip()
        df = df.fillna(0)
        return df
    except Exception:
        st.error("❌ Data file not found! Please ensure 'data.csv' is placed inside the 'data' folder.")
        st.info(f"Expected path: {data_path}")
        return None

df = load_and_clean_data()
if df is None:
    st.stop()

# =========================================================
# MCDA: MIN-MAX NORMALISATION 
# =========================================================
@st.cache_data(show_spinner="Normalising metrics...")
def normalise_dataset(raw_df):
    df = raw_df.copy()
    for col in ["ESG_Environmental", "ESG_Social", "ESG_Governance", "CarbonEmissions"]:
        lo, hi = df[col].min(), df[col].max()
        denom = (hi - lo) if hi != lo else 1.0
        df[f"{col}_norm"] = (df[col] - lo) / denom

    # --- Ethical Risk (E_R) -------------------------------------------
    df["ER_norm"] = 1.0 - df["ESG_Governance_norm"]

    # --- Computational Cost (C_C) -------------------------------------
    df["CC_norm"] = df["CarbonEmissions_norm"]

    return df

df = normalise_dataset(df)

# =========================================================
# NSI COMPUTATION HELPER
# =========================================================
def compute_nsi(frame, a, b):
    raw = (
        a * (frame["ESG_Environmental_norm"] + frame["ESG_Social_norm"])
        - b * (frame["CC_norm"] + frame["ER_norm"])
    )
    return (raw + 1.0) * 50.0

# =========================================================
# MACHINE LEARNING: NSI CLASSIFICATION MODEL
# =========================================================
ML_FEATURES = [
    "ESG_Environmental_norm",
    "ESG_Social_norm",
    "ESG_Governance_norm",
    "CC_norm",
]
ML_FEATURE_LABELS = {
    "ESG_Environmental_norm": "Environmental Benefits (E_B)",
    "ESG_Social_norm":        "Social Benefits (S_B)",
    "ESG_Governance_norm":    "Governance Quality (1 - E_R)",
    "CC_norm":                "Computational Costs (C_C)",
}
ML_CLASS_NAMES = ["High Risk", "Moderate Performer", "Sustainable Leader"]


@st.cache_data(show_spinner="Training Random Forest classifier…")
def train_nsi_classifier(_df_norm, alpha_val, beta_val):
    """
    Train a Random Forest classifier that predicts NSI class
    (High Risk / Moderate Performer / Sustainable Leader)
    from the four normalised ESG feature inputs.

    Returns a dict with model, metrics, and supporting arrays.
    """
    # Compute NSI labels for every record in the full dataset
    nsi_all = compute_nsi(_df_norm, alpha_val, beta_val)
    p33_v = float(nsi_all.quantile(0.33))
    p66_v = float(nsi_all.quantile(0.66))

    def _label(s):
        if s >= p66_v: return 2   # Sustainable Leader
        if s >= p33_v: return 1   # Moderate Performer
        return 0                   # High Risk

    labels = nsi_all.apply(_label).values
    X = _df_norm[ML_FEATURES].values

    # 80 / 20 stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42, stratify=labels
    )

    clf = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted")
    rec  = recall_score(y_test, y_pred, average="weighted")
    f1   = f1_score(y_test, y_pred, average="weighted")
    cm   = confusion_matrix(y_test, y_pred)
    fi   = clf.feature_importances_

    # Per-class report dict
    report = classification_report(
        y_test, y_pred,
        target_names=ML_CLASS_NAMES,
        output_dict=True
    )

    return {
        "clf": clf,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm,
        "feature_importances": fi,
        "report": report,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "p33": p33_v,
        "p66": p66_v,
    }


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.header("🔍 Analysis Parameters")

# --- Company Selection ---
company_list = df["CompanyName"].unique()
selected_company = st.sidebar.selectbox("Choose a Company:", company_list)

# --- Year Selection ---
company_filtered = df[df["CompanyName"] == selected_company]
available_years = sorted(company_filtered["Year"].unique())
selected_year = st.sidebar.select_slider(
    "Select Analysis Year:",
    options=available_years,
    value=max(available_years)
)

st.sidebar.markdown("---")

# --- Weighting Factors (Core Research Parameters) ---
st.sidebar.header("⚖️ Weighting Factors")
st.sidebar.caption(
    "Alpha and Beta are contextual weighting coefficients that reflect the relative priority of benefits vs costs in a specific deployment context."
)
alpha = st.sidebar.slider("Alpha (Benefits Weight)", 0.0, 1.0, 0.5, 0.1)
beta  = st.sidebar.slider("Beta (Costs/Risks Weight)", 0.0, 1.0, 0.5, 0.1)

st.sidebar.markdown("---")

# --- Malaysian Industry Configuration Templates ---
st.sidebar.header("🇲🇾 Malaysian Context")

INDUSTRY_PRESETS = {
    "General":              {"alpha": 0.5, "beta": 0.5, "note": "Balanced weighting — suitable for cross-sector analysis."},
    "Retail & E-commerce":  {"alpha": 0.6, "beta": 0.4, "note": "Greenwashing detection emphasis; packaging reduction priority."},
    "Palm Oil & Agriculture": {"alpha": 0.5, "beta": 0.5, "note": "Biodiversity and water conservation — equal weights."},
    "Manufacturing":        {"alpha": 0.4, "beta": 0.6, "note": "Energy efficiency and circular economy — costs weighted higher."},
    "Tourism & Hospitality": {"alpha": 0.6, "beta": 0.4, "note": "Cultural preservation and community benefit tracking."},
}

industry_template = st.sidebar.selectbox(
    "Industry Configuration Template:",
    list(INDUSTRY_PRESETS.keys()),
    help="Pre-loaded Malaysian industry templates. Adjust alpha/beta above if needed."
)
preset = INDUSTRY_PRESETS[industry_template]
if industry_template != "General":
    st.sidebar.info(
        f"**{industry_template}:** {preset['note']}\n\n"
        f"Suggested alpha = {preset['alpha']}, beta = {preset['beta']}"
    )

# =========================================================
# DATA FILTERING
# =========================================================
company_full_history = df[df["CompanyName"] == selected_company].copy()
company_full_history["NSI_Trend"] = compute_nsi(company_full_history, alpha, beta)

company_data = company_full_history[company_full_history["Year"] == selected_year].iloc[0]

# =========================================================
# NSI CALCULATION ENGINE  
# =========================================================
eb_val = float(company_data["ESG_Environmental_norm"])  # Environmental Benefits
sb_val = float(company_data["ESG_Social_norm"])         # Social Benefits
cc_val = float(company_data["CC_norm"])                 # Computational Costs
er_val = float(company_data["ER_norm"])                 # Ethical Risk

nsi_score = float(
    compute_nsi(
        company_full_history[company_full_history["Year"] == selected_year],
        alpha, beta
    ).iloc[0]
)

# --- Dynamic NSI thresholds from dataset percentiles ---
df["NSI_All"] = compute_nsi(df, alpha, beta)
p33 = float(df["NSI_All"].quantile(0.33))
p66 = float(df["NSI_All"].quantile(0.66))

def classify_nsi(score):
    if score >= p66:
        return "leader"
    if score >= p33:
        return "moderate"
    return "risk"

nsi_class = classify_nsi(nsi_score)

# --- Greenwashing proxy score ---
gw_score = er_val * eb_val * 100.0

# Train the ML model on the full normalised dataset
ml_results = train_nsi_classifier(df, alpha, beta)

# =========================================================
# UI LAYOUT: 6 TABS
# =========================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Impact Snapshot",
    "📈 Historical Trends",
    "🏢 Industry Benchmarking",
    "🔍 Greenwashing Risk",
    "🤖 ML Classification Model", 
    "📑 Data Repository",
])

# ──────────────────────────────────────────────────────────
# TAB 1: NSI Results Overview 
# ──────────────────────────────────────────────────────────
with tab1:
    st.subheader(f"Sustainability Impact Summary: {selected_company} ({selected_year})")
    st.subheader("NSI Mathematical Framework")
    st.latex(r"\large NSI = \alpha \times (E_B + S_B) - \beta \times (C_C + E_R)")

    with st.expander("📖 Variable Definitions & Operationalisation", expanded=False):
        st.markdown("""
| Symbol | Variable | Operationalisation |
|--------|----------|--------------------|
| $E_B$ | Environmental Benefits | Min-Max normalised `ESG_Environmental` score |
| $S_B$ | Social Benefits | Min-Max normalised `ESG_Social` score |
| $C_C$ | Computational Costs | Min-Max normalised `CarbonEmissions` |
| $E_R$ | Ethical Risk | `1 - normalised ESG_Governance` *(low governance = high risk)* |
| $\\alpha$ | Benefits weight | Adjustable — set via sidebar slider |
| $\\beta$ | Costs/Risks weight | Adjustable — set via sidebar slider |

Normalisation : All inputs scaled to [0, 1] using Min-Max normalisation across the full dataset before NSI aggregation. 
                NSI is then rescaled to [0–100] where 50 = Neutral Midpoint.
        """)

    st.divider()

    # Four Core Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Environmental Benefits ($E_B$)", f"{eb_val:.3f}",
              help="Normalised [0-1]. Higher = stronger environmental performance.")
    m2.metric("Social Benefits ($S_B$)", f"{sb_val:.3f}",
              help="Normalised [0-1]. Higher = better social outcomes.")
    m3.metric("Computational Costs ($C_C$)", f"{cc_val:.3f}",
              help="Normalised [0-1]. Higher = greater carbon footprint.")
    m4.metric("Ethical Risk ($E_R$)", f"{er_val:.3f}",
              help="Normalised [0-1]. Derived as 1 - ESG_Governance_norm. Higher = weaker governance.")

    st.divider()

    # Final NSI Score & Assessment
    col1, col2 = st.columns([1, 2])
    with col1:
        delta_val = nsi_score - 50
        st.metric(
            "OVERALL NSI SCORE",
            f"{nsi_score:.1f}",
            delta=f"{delta_val:+.1f} vs neutral midpoint (50)",
            delta_color="normal" if nsi_score >= 50 else "inverse"
        )
        st.caption(
            f"Dynamic Thresholds (33rd / 66th Percentile of Full Dataset):\n" 
            f"Leader ≥ {p66:.1f}  |  Moderate ≥ {p33:.1f}  |  High Risk < {p33:.1f}"
        )
    with col2:
        if nsi_class == "leader":
            st.success("""
✅ Sustainable Leader: High net positive impact. AI practices align well with ethical sustainability goals. 
                       Low greenwashing risk and high governance transparency detected.
""")
        elif nsi_class == "moderate":
            st.warning("""
⚠️ Moderate Performer: Positive benefits exist, but AI computational costs and governance risks require strategic improvement.
""")
        else:
            st.error("""
🚨 High Risk: Potential greenwashing detected, excessive carbon footprint or weak governance practices identified. 
                Immediate review recommended.
""")

    # --------------------------
    # RADAR CHART (INSIDE TAB1)
    # --------------------------
    st.markdown("NSI Component Radar")
    radar_fig = go.Figure(go.Scatterpolar(
        r=[eb_val, sb_val, 1.0 - cc_val, 1.0 - er_val], 
        theta=[
            "Environmental Benefits (E_B)", 
            "Social Benefits (S_B)",
            "Low Carbon Cost (1 - C_C)",
            "Good Governance (1 - E_R)"
        ],
        fill="toself",
        name=selected_company,
        line_color="#2d7a4f",
        line_width=3,  # Thicken line for better visibility
        fillcolor="rgba(45,122,79,0.3)",  # Slight opacity (no text obstruction)
        textfont=dict(size=12, color="#000000")  # Data point text style
    ))

    # Core style optimization: Ensure text is fully visible
    radar_fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True, 
                range=[0, 1],
                tickfont=dict(size=11, color="#000000"),  # Radial tick text (size/color)
                tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0],    # Full tick values (no overlap)
                ticktext=["0", "0.2", "0.4", "0.6", "0.8", "1.0"]
            ),
            angularaxis=dict(
                tickfont=dict(size=12, color="#000000"),  # Angular labels
                linewidth=2  # Thicken axis line for clarity
            )
        ),
        title=dict(
            text=f"NSI Component Profile — {selected_company} ({selected_year})",
            font=dict(size=14),
            x=0.5  # Center title
        ),
        height=500,  # Extra height for label spacing
        font=dict(family="Arial", color="#000000"),  # Global font style
        paper_bgcolor="#ffffff",  # White background (contrast for text)
        plot_bgcolor="#ffffff"
    )
    st.plotly_chart(radar_fig, use_container_width=True)

    # Caption with new lines for each point (readable format)
    st.caption(
        "Note:\n"  # Start note with clear heading
        "• Low Carbon Cost = 1 - Computational Cost (higher value = lower carbon footprint)\n"
        "• Good Governance = 1 - Ethical Risk (higher value = better governance practices)\n"
        "• Larger shaded area in the radar = better overall sustainability performance"
    )

# ──────────────────────────────────────────────────────────
# TAB 2: Historical Trends 
# ──────────────────────────────────────────────────────────
with tab2:
    st.subheader("Historical NSI Performance Analysis")

    yr_min = int(company_full_history["Year"].min())
    yr_max = int(company_full_history["Year"].max())

    # NSI trend line with threshold reference lines
    fig = px.line(
        company_full_history,
        x="Year",
        y="NSI_Trend",
        markers=True,
        title=f"Net Sustainability Impact Trajectory: {selected_company} ({yr_min}–{yr_max})",
        labels={"NSI_Trend": "NSI Score (0–100)", "Year": "Fiscal Year"}
    )
    fig.add_hline(y=50,  line_dash="dash", line_color="gray",
                  annotation_text="Neutral midpoint (50)")
    fig.add_hline(y=p66, line_dash="dot",  line_color="green",
                  annotation_text=f"Leader threshold ({p66:.1f})")
    fig.add_hline(y=p33, line_dash="dot",  line_color="orange",
                  annotation_text=f"Risk threshold ({p33:.1f})")
    st.plotly_chart(fig, use_container_width=True)

    # Per-component trend lines
    st.markdown("#### Individual Component Trends")
    comp_df = company_full_history.melt(
        id_vars=["Year"],
        value_vars=["ESG_Environmental_norm", "ESG_Social_norm", "CC_norm", "ER_norm"],
        var_name="Component",
        value_name="Value"
    )
    comp_df["Component"] = comp_df["Component"].map({
        "ESG_Environmental_norm": "E_B — Environmental Benefits",
        "ESG_Social_norm":        "S_B — Social Benefits",
        "CC_norm":                "C_C — Computational Costs",
        "ER_norm":                "E_R — Ethical Risk"
    })
    fig2 = px.line(
        comp_df, x="Year", y="Value", color="Component", markers=True,
        title="NSI Component Trends (Normalised [0–1])",
        labels={"Value": "Normalised Score [0–1]"}
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.info(
        "💡 BIA Insight: Component trends reveal which dimension is driving NSI improvements or declines over time — useful for targeted strategic interventions."
    )

# ──────────────────────────────────────────────────────────
# TAB 3: Industry Benchmarking 
# ──────────────────────────────────────────────────────────
with tab3:
    st.subheader("Cross-Industry NSI Benchmarking")
    st.write(f"Comparing normalised, MCDA-weighted NSI scores across sectors for **{selected_year}**.")

    # Calculate NSI for all companies in selected year
    bench_df = df[df["Year"] == selected_year].copy()
    bench_df["NSI_Calc"] = compute_nsi(bench_df, alpha, beta)

    # Group by industry
    industry_avg = bench_df.groupby("Industry")["NSI_Calc"].mean().reset_index()
    industry_avg = industry_avg.sort_values("NSI_Calc", ascending=False)

    cross_avg = float(industry_avg["NSI_Calc"].mean())
    diff = nsi_score - cross_avg

    # Industry comparison bar chart
    fig_ind = px.bar(
        industry_avg,
        x="Industry",
        y="NSI_Calc",
        color="NSI_Calc",
        color_continuous_scale="Greens",
        title=f"Average Industry NSI Performance ({selected_year})",
        labels={"NSI_Calc": "Mean NSI Score (0–100)"}
    )
    fig_ind.add_hline(y=nsi_score, line_dash="dot", line_color="red",
                      annotation_text=f"{selected_company} ({nsi_score:.1f})")
    fig_ind.add_hline(y=cross_avg, line_dash="dash", line_color="blue",
                      annotation_text=f"Cross-industry avg ({cross_avg:.1f})")
    st.plotly_chart(fig_ind, use_container_width=True)

    # Company rank within its own industry sector
    comp_industry_vals = bench_df[bench_df["CompanyName"] == selected_company]["Industry"].values
    if len(comp_industry_vals) > 0:
        comp_industry = comp_industry_vals[0]
        peer_df = (
            bench_df[bench_df["Industry"] == comp_industry]
            .sort_values("NSI_Calc", ascending=False)
            .reset_index(drop=True)
        )
        rank_rows = peer_df[peer_df["CompanyName"] == selected_company]
        rank = int(rank_rows.index[0]) + 1 if not rank_rows.empty else "N/A"

        st.info(
            f"💡 Research Insight: In {selected_year}, {selected_company} scored "
            f"{nsi_score:.1f}, which is {abs(diff):.1f} points "
            f"{'above ↑' if diff > 0 else 'below ↓'} the cross-industry average "
            f"({cross_avg:.1f}). Within its sector ({comp_industry}), it ranks "
            f"#{rank} of {len(peer_df)} companies."
        )

        st.markdown("#### Peer Comparison within Industry")
        fig_peer = px.bar(
            peer_df,
            x="CompanyName",
            y="NSI_Calc",
            color=peer_df["CompanyName"].apply(
                lambda c: "Selected" if c == selected_company else "Peer"
            ),
            color_discrete_map={"Selected": "#2d7a4f", "Peer": "#a8d5b5"},
            title=f"{comp_industry} — Company NSI Ranking ({selected_year})",
            labels={"NSI_Calc": "NSI Score (0–100)", "CompanyName": "Company"}
        )
        st.plotly_chart(fig_peer, use_container_width=True)

# ──────────────────────────────────────────────────────────
# TAB 4: Greenwashing Risk Assessment 
# ──────────────────────────────────────────────────────────
with tab4:
    st.subheader("Greenwashing Risk Assessment")
    st.caption(
        "Greenwashing risk score derived from structured ESG metrics using the NSI framework — combining environmental benefit claims against governance accountability."
    )

    col_a, col_b = st.columns([1, 2])

    with col_a:
        if gw_score >= 50:
            st.error(
                f"Greenwashing Risk: HIGH\n\n"
                f"Score: {gw_score:.1f} / 100\n\n"
                f"High environmental claims combined with weak governance — "
                f"significant misalignment between stated ESG performance and accountability."
            )
        elif gw_score >= 25:
            st.warning(
                f"Greenwashing Risk: MODERATE\n\n"
                f"Score: {gw_score:.1f} / 100\n\n"
                f"Partial misalignment between environmental benefit claims and governance quality — "
                f"sustainability messaging warrants closer scrutiny."
            )
        else:
            st.success(
                f"Greenwashing Risk: LOW\n\n"
                f"Score: {gw_score:.1f} / 100\n\n"
                f"Environmental claims are substantiated by strong governance accountability — "
                f"low risk of deceptive sustainability messaging."
            )

    with col_b:
        st.markdown(""" Model Formula:

> Greenwashing Risk = $E_R$ × $E_B$ × 100

| Term | Meaning |
|------|---------|
| $E_R$ | Ethical Risk = inverse governance score (`1 - ESG_Governance_norm`) |
| $E_B$ | Normalised environmental benefit claims (`ESG_Environmental_norm`) |

Interpretation: Greenwashing is operationalised as the product of high environmental benefit claims ($E_B$)
and low governance accountability ($E_R$). A company making strong green claims while exhibiting weak governance
receives a high greenwashing risk score — consistent with the thesis definition of greenwashing as
*"adaptive deception enabled by AI-driven marketing."*
        """)

    # Industry greenwashing comparison
    bench_df_gw = df[df["Year"] == selected_year].copy()
    bench_df_gw["GW_Risk"] = bench_df_gw["ER_norm"] * bench_df_gw["ESG_Environmental_norm"] * 100.0

    industry_gw = (
        bench_df_gw.groupby("Industry")["GW_Risk"]
        .mean().reset_index()
        .sort_values("GW_Risk", ascending=False)
    )
    fig_gw = px.bar(
        industry_gw,
        x="Industry",
        y="GW_Risk",
        color="GW_Risk",
        color_continuous_scale="Reds",
        title=f"Industry-Average Greenwashing Risk — {selected_year}",
        labels={"GW_Risk": "Greenwashing Risk Score (0–100)"}
    )
    fig_gw.add_hline(y=gw_score, line_dash="dot", line_color="darkred",
                     annotation_text=f"{selected_company} ({gw_score:.1f})")
    st.plotly_chart(fig_gw, use_container_width=True)

    st.info(
        "⚠️ Research Note: This greenwashing risk score is grounded in the thesis definition of greenwashing as high $E_B$ claims combined with low governance accountability ($E_R$). "
        "A high score indicates a structural ESG misalignment that is a key precondition for greenwashing behaviour in AI-driven marketing strategies."
    )

# ──────────────────────────────────────────────────────────
# TAB 5: Machine Learning — NSI Classification Model
# ──────────────────────────────────────────────────────────
with tab5:
    st.subheader("Random Forest NSI Classification Model")
    st.caption(
        "A supervised machine learning model trained to classify companies into "
        "Sustainable Leader / Moderate Performer / High Risk categories "
        "using the four normalised ESG input features."
    )

    st.markdown("#### Model Architecture")
    st.markdown("""
| Parameter | Value |
|-----------|-------|
| Algorithm | Random Forest Classifier |
| Number of Trees (n_estimators) | 100 |
| Train / Test Split | 80% / 20% (stratified) |
| Training Records | {:,} |
| Testing Records | {:,} |
| Random State | 42 |
| Target Variable | NSI Classification (High Risk=0 / Moderate=1 / Leader=2) |
| Input Features | $E_B$, $S_B$, Governance norm, $C_C$ (4 normalised ESG variables) |
""".format(ml_results["train_size"], ml_results["test_size"]))

    st.divider()

    # ── Overall performance metrics ──────────────────────────
    st.markdown("#### Overall Model Performance (Test Set)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy",  f"{ml_results['accuracy']:.4f}",
              help="Overall percentage of correct predictions on the test set.")
    c2.metric("Precision", f"{ml_results['precision']:.4f}",
              help="Weighted-average precision across all three classes.")
    c3.metric("Recall",    f"{ml_results['recall']:.4f}",
              help="Weighted-average recall across all three classes.")
    c4.metric("F1-Score",  f"{ml_results['f1']:.4f}",
              help="Weighted-average harmonic mean of precision and recall.")

    st.divider()

    # ── Per-class metrics table ───────────────────────────────
    st.markdown("#### Per-Class Classification Report")
    report = ml_results["report"]
    rows = []
    for cls in ML_CLASS_NAMES:
        r = report[cls]
        rows.append({
            "Class": cls,
            "Precision": f"{r['precision']:.4f}",
            "Recall":    f"{r['recall']:.4f}",
            "F1-Score":  f"{r['f1-score']:.4f}",
            "Support":   int(r["support"]),
        })
    st.dataframe(
        pd.DataFrame(rows).set_index("Class"),
        use_container_width=True
    )

    st.divider()

    # ── Confusion matrix heatmap ─────────────────────────────
    st.markdown("#### Confusion Matrix")
    cm = ml_results["confusion_matrix"]
    fig_cm = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=ML_CLASS_NAMES,
        y=ML_CLASS_NAMES,
        color_continuous_scale="Blues",
        text_auto=True,
        title="Confusion Matrix — NSI Classification (Test Set)",
        aspect="auto",
    )
    fig_cm.update_layout(height=420)
    st.plotly_chart(fig_cm, use_container_width=True)

    st.divider()

    # ── Feature importance bar chart ─────────────────────────
    st.markdown("#### Feature Importance (Gini Impurity)")
    fi = ml_results["feature_importances"]
    fi_df = pd.DataFrame({
        "Feature": [ML_FEATURE_LABELS[f] for f in ML_FEATURES],
        "Importance": fi,
    }).sort_values("Importance", ascending=True)

    fig_fi = px.bar(
        fi_df, x="Importance", y="Feature", orientation="h",
        color="Importance", color_continuous_scale="Greens",
        title="Feature Importance — Which ESG Dimension Drives NSI Classification?",
        labels={"Importance": "Gini Importance Score"}
    )
    fig_fi.update_layout(height=360, yaxis_title="")
    st.plotly_chart(fig_fi, use_container_width=True)

    top_feature_idx = int(fi.argmax())
    top_feature_name = ML_FEATURE_LABELS[ML_FEATURES[top_feature_idx]]
    bottom_feature_idx = int(fi.argmin())
    bottom_feature_name = ML_FEATURE_LABELS[ML_FEATURES[bottom_feature_idx]]
    st.info(
        f"🔬 Research Insight: **{top_feature_name}** is the most important feature "
        f"in the classifier (Gini importance: {fi[top_feature_idx]:.4f}), while "
        f"**{bottom_feature_name}** contributes the least ({fi[bottom_feature_idx]:.4f}). "
        f"This data-driven result reflects which ESG dimension most strongly determines "
        f"a company's sustainability classification under the current alpha/beta weighting."
    )

    st.divider()

    # ── Predict classification for selected company ───────────
    st.markdown(f"#### Live Prediction: {selected_company} ({selected_year})")
    input_arr = np.array([[eb_val, sb_val, 1.0 - er_val, cc_val]])
    prediction = ml_results["clf"].predict(input_arr)[0]
    proba      = ml_results["clf"].predict_proba(input_arr)[0]

    pred_label = ML_CLASS_NAMES[prediction]
    if prediction == 2:
        st.success(f"✅ Predicted Class: **{pred_label}**")
    elif prediction == 1:
        st.warning(f"⚠️ Predicted Class: **{pred_label}**")
    else:
        st.error(f"🚨 Predicted Class: **{pred_label}**")

    st.markdown("**Class Probabilities:**")
    prob_df = pd.DataFrame({
        "Class": ML_CLASS_NAMES,
        "Probability": [f"{p:.4f}" for p in proba],
    })
    st.dataframe(prob_df.set_index("Class"), use_container_width=True)

    st.caption(
        "The live prediction uses the same four normalised ESG input values "
        "($E_B$, $S_B$, $ESG_Governance_norm$, $C_C$) computed for the selected company "
        "and year. The prediction is independent of the rule-based NSI threshold "
        "classification — agreement between the two methods validates both approaches."
    )

# ──────────────────────────────────────────────────────────
# TAB 6: Raw Data Repository 
# ──────────────────────────────────────────────────────────
with tab6:
    st.subheader("Source Data Audit Repository")
    st.write(
        f"Displaying raw ESG metrics **and** normalised NSI inputs for "
        f"{selected_company} from the Kaggle ESG Dataset to ensure "
        f"transparency and auditability."
    )

    display_cols = [
        "Year", "CompanyName", "Industry",
        "ESG_Environmental", "ESG_Environmental_norm",
        "ESG_Social",        "ESG_Social_norm",
        "ESG_Governance",    "ESG_Governance_norm",
        "CarbonEmissions",   "CC_norm",
        "ER_norm",           "NSI_Trend"
    ]
    display_cols = [c for c in display_cols if c in company_full_history.columns]
    st.dataframe(company_full_history[display_cols].round(4), use_container_width=True)

    # CSV Export
    csv_data = company_full_history.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Export Company Data (CSV)",
        data=csv_data,
        file_name=f"{selected_company}_NSI_Data.csv",
        mime="text/csv"
    )

# =========================================================
# FOOTER 
# =========================================================
st.write("---")
st.caption("© 2026 Multimedia University | FYP: Artificial Intelligence in Sustainability Marketing")
