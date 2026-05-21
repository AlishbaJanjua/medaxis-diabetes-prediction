import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# ─────────────────────────────────────────────────
# 1. PAGE CONFIG
# ─────────────────────────────────────────────────
st.set_page_config(
    page_title="MedAxis | Clinical Intelligence",
    page_icon="⚕️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────────
# 2. ULTRA-PREMIUM CSS (UNCHANGED)
# ─────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --ink:        #0D0F14;
    --ink-soft:   #3D4251;
    --ink-mute:   #8891A5;
    --canvas:     #F5F4F0;
    --surface:    #FDFCFA;
    --line:       #E8E5DF;
    --gold:       #C9A84C;
    --gold-light: #F0E3B8;
    --emerald:    #1A6650;
    --emerald-bg: #EAF4EF;
    --crimson:    #9B1B2A;
    --crimson-bg: #FDF0F1;
    --accent:     #1C3D72;
    --mono:       'JetBrains Mono', monospace;
}

*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"],
[data-testid="block-container"] {
    background-color: var(--canvas) !important;
    color: var(--ink) !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Remove Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }
.block-container { padding-top: 0 !important; max-width: 860px !important; }

/* ══════════════════════════════════════
   MASTHEAD
══════════════════════════════════════ */
.masthead {
    position: relative;
    background-color: var(--ink);
    border-radius: 0 0 20px 20px;
    padding: 48px 44px 44px;
    margin-bottom: 36px;
    overflow: hidden;
}
.masthead::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 320px; height: 320px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(201,168,76,0.12) 0%, transparent 70%);
    pointer-events: none;
}
.masthead::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--gold) 0%, transparent 60%);
}
.masthead-eyebrow {
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--gold);
    margin-bottom: 14px;
}
.masthead h1 {
    font-family: 'DM Serif Display', serif !important;
    font-size: 2.8em !important;
    font-weight: 400 !important;
    color: #FFFFFF !important;
    margin: 0 0 10px 0 !important;
    line-height: 1.15 !important;
    letter-spacing: -0.5px;
}
.masthead-sub {
    font-size: 0.95em;
    color: #7A8499;
    font-weight: 300;
    letter-spacing: 0.2px;
}
.masthead-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(201,168,76,0.12);
    border: 1px solid rgba(201,168,76,0.3);
    border-radius: 20px;
    padding: 4px 12px;
    font-family: var(--mono);
    font-size: 10px;
    color: var(--gold);
    letter-spacing: 1px;
    margin-top: 20px;
}
.badge-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--gold);
    animation: pulse 2s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.8); }
}

/* ══════════════════════════════════════
   SECTION LABELS
══════════════════════════════════════ */
.section-label {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 18px;
    margin-top: 4px;
}
.section-label-line {
    flex: 1;
    height: 1px;
    background: var(--line);
}
.section-label-text {
    font-family: var(--mono);
    font-size: 9px;
    font-weight: 600;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: var(--ink-mute);
    white-space: nowrap;
}

/* ══════════════════════════════════════
   INPUT PANEL
══════════════════════════════════════ */
.panel {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 28px 28px 20px;
    margin-bottom: 18px;
    position: relative;
}
.panel::before {
    content: attr(data-index);
    position: absolute;
    top: 20px; right: 24px;
    font-family: 'DM Serif Display', serif;
    font-size: 3.5em;
    color: var(--line);
    line-height: 1;
    pointer-events: none;
    user-select: none;
}

/* ══════════════════════════════════════
   STREAMLIT WIDGET OVERRIDES
══════════════════════════════════════ */
label[data-testid="stWidgetLabel"] p,
.stNumberInput label p,
.stSelectbox label p {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 11.5px !important;
    font-weight: 500 !important;
    letter-spacing: 0.4px !important;
    color: var(--ink-soft) !important;
    text-transform: uppercase !important;
}

.stNumberInput input {
    background: var(--canvas) !important;
    border: 1.5px solid var(--line) !important;
    border-radius: 8px !important;
    font-family: var(--mono) !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
    padding: 12px 16px !important;
    transition: border-color 0.2s;
}
.stNumberInput input:focus {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 3px rgba(201,168,76,0.12) !important;
    background: var(--surface) !important;
}

div[data-baseweb="select"] > div {
    background: var(--canvas) !important;
    border: 1.5px solid var(--line) !important;
    border-radius: 8px !important;
    font-family: var(--mono) !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
}
div[data-baseweb="select"] > div:focus-within {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 3px rgba(201,168,76,0.12) !important;
}

/* ══════════════════════════════════════
   CTA BUTTON
══════════════════════════════════════ */
.stButton > button {
    background: var(--ink) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
    padding: 18px 32px !important;
    width: 100% !important;
    cursor: pointer !important;
    position: relative !important;
    overflow: hidden !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 20px rgba(13,15,20,0.18) !important;
}
.stButton > button::before {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--gold), transparent);
}
.stButton > button:hover {
    background: #1C2030 !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(13,15,20,0.25) !important;
}

/* ══════════════════════════════════════
   RESULT CARDS
══════════════════════════════════════ */
.result-wrap {
    border-radius: 14px;
    padding: 32px;
    margin-top: 28px;
    position: relative;
    overflow: hidden;
}
.result-wrap.healthy {
    background: var(--emerald-bg);
    border: 1px solid #B2D8C8;
    border-left: 5px solid var(--emerald);
}
.result-wrap.diabetic {
    background: var(--crimson-bg);
    border: 1px solid #F0C0C4;
    border-left: 5px solid var(--crimson);
}
.result-verdict {
    font-family: 'DM Serif Display', serif;
    font-size: 1.65em;
    font-weight: 400;
    margin: 0 0 6px 0;
    line-height: 1.2;
}
.result-wrap.healthy .result-verdict { color: var(--emerald); }
.result-wrap.diabetic .result-verdict { color: var(--crimson); }
.result-desc {
    font-size: 13px;
    font-weight: 400;
    color: var(--ink-soft);
    margin-bottom: 24px;
    line-height: 1.6;
}
.result-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
}
.result-kpi {
    background: rgba(255,255,255,0.75);
    border-radius: 8px;
    padding: 14px 16px;
    backdrop-filter: blur(4px);
    border: 1px solid rgba(0,0,0,0.03);
}
.result-kpi-label {
    font-family: var(--mono);
    font-size: 9px;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--ink-mute);
    margin-bottom: 6px;
}
.result-kpi-value {
    font-family: 'DM Serif Display', serif;
    font-size: 1.7em;
    line-height: 1;
}
.result-wrap.healthy .result-kpi-value { color: var(--emerald); }
.result-wrap.diabetic .result-kpi-value { color: var(--crimson); }

/* ══════════════════════════════════════
   GRAPH CONTAINER
══════════════════════════════════════ */
.chart-wrap {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 30px;
    margin-top: 30px;
}
.chart-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.4em;
    color: var(--ink);
    margin-bottom: 6px;
}
.chart-sub {
    font-family: 'DM Sans', sans-serif;
    font-size: 13.5px;
    color: var(--ink-soft);
    margin-bottom: 24px;
    line-height: 1.5;
}
.chart-divider {
    height: 1px;
    background: var(--line);
    margin-bottom: 24px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────
# 3. DATA PIPELINE
# ─────────────────────────────────────────────────
@st.cache_resource(show_spinner="Initializing Clinical Engine...")
def build_clinical_pipeline():
    data = pd.read_csv("diabetes_prediction_dataset.csv")

    mode_val = data[data['smoking_history'] != 'No Info']['smoking_history'].mode()[0]
    data['smoking_history'] = data['smoking_history'].replace('No Info', mode_val)
    data.drop_duplicates(inplace=True)

    le = LabelEncoder()
    data['gender'] = le.fit_transform(data['gender'])

    data['Gender_Age_Risk'] = data['gender'] * data['age']
    data = pd.get_dummies(data, columns=['smoking_history'], drop_first=True)

    if 'smoking_history_current' in data.columns:
        data['Smoker_BMI_Risk'] = data['smoking_history_current'].astype(int) * data['bmi']
    else:
        last_ohe = [c for c in data.columns if c.startswith('smoking_history_')][-1]
        data['Smoker_BMI_Risk'] = data[last_ohe].astype(int) * data['bmi']

    data['Risk_Score'] = data['HbA1c_level'] * data['blood_glucose_level']

    pca_feats = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data[pca_feats])
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(scaled)
    data['PCA1'] = pca_result[:, 0]
    data['PCA2'] = pca_result[:, 1]

    drop_cols = ['diabetes', 'age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
    X = data.drop(columns=drop_cols)
    y = data['diabetes']
    feature_cols = list(X.columns)

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    ohe_cols = [c for c in feature_cols if c.startswith('smoking_history_')]
    return model, scaler, pca, le, feature_cols, ohe_cols, data

model, scaler, pca_obj, le, fcols, ohe_cols, processed_data = build_clinical_pipeline()

# ─────────────────────────────────────────────────
# 4. MASTHEAD
# ─────────────────────────────────────────────────
st.markdown("""
<div class="masthead">
  <div class="masthead-eyebrow">MedAxis Intelligence Platform</div>
  <h1>Clinical Diabetes<br><em>Risk Assessment</em></h1>
  <div class="masthead-sub">Advanced predictive modeling for healthcare professionals — enter patient data below</div>
  <div class="masthead-badge">
    <span class="badge-dot"></span>
    Logistic Regression · PCA · Live Inference
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────
# 5. INPUT PANELS
# ─────────────────────────────────────────────────
st.markdown("""
<div class="section-label">
  <span class="section-label-text">Patient Profile</span>
  <span class="section-label-line"></span>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="panel" data-index="01">', unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    age_v = st.number_input("Biological Age (Years)", 1, 100, 45)
    gender_v = st.selectbox("Biological Gender", ["Female", "Male"])
with col2:
    bmi_v = st.number_input("Body Mass Index (BMI)", 10.0, 75.0, 26.4, step=0.1)
    smoking_v = st.selectbox("Smoking History", ["never", "current", "former", "ever", "not current"])
st.markdown('</div>', unsafe_allow_html=True)

st.markdown("""
<div class="section-label" style="margin-top:8px;">
  <span class="section-label-text">Laboratory Results</span>
  <span class="section-label-line"></span>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="panel" data-index="02">', unsafe_allow_html=True)
col3, col4 = st.columns(2)
with col3:
    glucose_v = st.number_input("Postprandial Glucose (mg/dL)", 50, 300, 110)
    hba1c_v = st.number_input("HbA1c Percentage (%)", 3.0, 15.0, 5.5, step=0.1)
with col4:
    hypertension_v = st.selectbox("Hypertension Diagnosis?", ["No", "Yes"])
    heart_disease_v = st.selectbox("Cardiovascular Disease?", ["No", "Yes"])
st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────
# 6. PREDICT & RENDER
# ─────────────────────────────────────────────────
if st.button("Generate Clinical Assessment", use_container_width=True):

    g_enc = int(le.transform([gender_v])[0])
    gender_age_risk = g_enc * age_v

    ohe_vals = {}
    for col in ohe_cols:
        cat = col.replace('smoking_history_', '')
        ohe_vals[col] = 1 if smoking_v == cat else 0

    last_ohe_col = ohe_cols[-1]
    smoker_bmi_risk = ohe_vals[last_ohe_col] * bmi_v
    risk_score = hba1c_v * glucose_v

    pca_input = scaler.transform([[age_v, bmi_v, hba1c_v, glucose_v]])
    pca_out = pca_obj.transform(pca_input)
    pca1_v, pca2_v = pca_out[0]

    row = {
        'gender': g_enc,
        'hypertension': 1 if hypertension_v == "Yes" else 0,
        'heart_disease': 1 if heart_disease_v == "Yes" else 0,
        'Gender_Age_Risk': gender_age_risk,
        'Smoker_BMI_Risk': smoker_bmi_risk,
        'Risk_Score': risk_score,
        'PCA1': pca1_v,
        'PCA2': pca2_v
    }
    for col in ohe_cols:
        row[col] = ohe_vals[col]

    X_user = pd.DataFrame([row])[fcols]
    pred = model.predict(X_user)[0]
    prob = model.predict_proba(X_user)[0][1] * 100

    # ── UPDATED RESULT CARD (Healthy/Unhealthy, 2 Decimal Places, No Risk Index) ──
    if pred == 1:
        st.markdown(f"""
        <div class="result-wrap diabetic">
          <div class="result-verdict">Diabetic Indicators Detected</div>
          <div class="result-desc">
            The patient's clinical matrix indicates elevated risk. Immediate specialist consultation is advised.
          </div>
          <div class="result-grid">
            <div class="result-kpi">
              <div class="result-kpi-label">Clinical Status</div>
              <div class="result-kpi-value">Unhealthy</div>
            </div>
            <div class="result-kpi">
              <div class="result-kpi-label">Risk Probability</div>
              <div class="result-kpi-value">{prob:.2f}%</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-wrap healthy">
          <div class="result-verdict">Normal Parameters Verified</div>
          <div class="result-desc">
            The patient's clinical matrix is within standard healthy thresholds. Routine monitoring recommended.
          </div>
          <div class="result-grid">
            <div class="result-kpi">
              <div class="result-kpi-label">Clinical Status</div>
              <div class="result-kpi-value">Healthy</div>
            </div>
            <div class="result-kpi">
              <div class="result-kpi-label">Risk Probability</div>
              <div class="result-kpi-value">{prob:.2f}%</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── VIBRANT CHARTS WITH EXPLANATIONS ──
    st.markdown("""
    <div class="chart-wrap">
      <div class="chart-title">Data Visualization & Benchmarking</div>
      <div class="chart-sub">
        <b>What this shows:</b> These graphs compare the current patient's profile against a global database of 100,000 medical records to visualize their exact risk standing.
      </div>
      <div class="chart-divider"></div>
    """, unsafe_allow_html=True)

    # Matplotlib global style
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DM Sans', 'Arial'],
        'axes.facecolor': 'none',
        'figure.facecolor': 'none',
        'axes.edgecolor': '#E8E5DF',
        'axes.linewidth': 1,
        'xtick.color': '#8891A5',
        'ytick.color': '#8891A5',
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'axes.grid': True,
        'grid.color': '#E8E5DF',
        'grid.linewidth': 0.8,
        'grid.linestyle': '-',
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    g_col1, g_col2 = st.columns(2)

    # ── CHART 1: PCA Scatter (VIBRANT COLORS) ──
    with g_col1:
        fig, ax = plt.subplots(figsize=(5, 4.5))

        healthy_s  = processed_data[processed_data['diabetes'] == 0].sample(400, random_state=42)
        diabetic_s = processed_data[processed_data['diabetes'] == 1].sample(400, random_state=42)

        # CHANGED: Colors made highly vibrant & solid (Alpha increased to 0.85)
        ax.scatter(healthy_s['PCA1'],  healthy_s['PCA2'],
                   color="#2FD90D", alpha=0.85, s=20, linewidths=0, label='Healthy Cohort')
        ax.scatter(diabetic_s['PCA1'], diabetic_s['PCA2'],
                   color="#F9073C", alpha=0.85, s=20, linewidths=0, label='At-Risk Cohort')

        # Patient star marker
        patient_color = '#0D0F14' # Dark Ink color for the Star so it pops out completely
        ax.scatter(pca1_v, pca2_v,
                   color=patient_color, edgecolors='#FFFFFF',
                   linewidth=1.5, s=350, marker='*',
                   zorder=10, label='This Patient')

        ax.set_xlabel('Component 1 (Physical Matrix)', fontsize=8.5, color='#3D4251', labelpad=8, fontweight='600')
        ax.set_ylabel('Component 2 (Clinical Sugar Matrix)', fontsize=8.5, color='#3D4251', labelpad=8, fontweight='600')

        legend = ax.legend(loc='lower left', fontsize=8, frameon=True,
                           facecolor='#FDFCFA', edgecolor='#E8E5DF',
                           framealpha=0.95)
        for text in legend.get_texts():
            text.set_color('#0D0F14')

        # Added Descriptive Title
        ax.set_title('PCA Spatial Distribution', fontsize=11, color='#0D0F14',
                     fontweight='bold', pad=12, loc='left')

        fig.tight_layout(pad=1.5)
        st.pyplot(fig)
        plt.close(fig)

    # ── CHART 2: Glucose Benchmark Bar (VIBRANT COLORS) ──
    with g_col2:
        fig2, ax2 = plt.subplots(figsize=(5, 4.5))

        labels  = ['This\nPatient', 'Healthy\nAverage', 'Diabetic\nAverage']
        values  = [glucose_v, 132.9, 194.1]
        
        # CHANGED: Solid Vibrant Colors, no transparency
        colors  = ["#0C1C43", "#30BD10", "#EA0B3B"] 
        bars = ax2.bar(labels, values, color=colors, width=0.48, zorder=3, edgecolor='none')

        for bar, val in zip(bars, values):
            ax2.text(bar.get_x() + bar.get_width() / 2,
                     val + 6,
                     f"{int(val)}",
                     ha='center', va='bottom',
                     fontsize=11, fontweight='bold', color='#0D0F14',
                     fontfamily='sans-serif')

        # Reference lines
        ax2.axhline(126, color="#000000", linewidth=1.5, linestyle='--',
                    alpha=0.8, zorder=2)
        ax2.text(2.38, 128, 'Diabetes\nThreshold', fontsize=8,
                 color="#000000", va='bottom', ha='right', alpha=0.9, fontweight='600')

        ax2.set_ylabel("Glucose Level (mg/dL)", fontsize=8.5,
                       color='#3D4251', labelpad=8, fontweight='600')
        ax2.set_ylim(0, 280)
        
        # Added Descriptive Title
        ax2.set_title('Primary Biomarker Comparison', fontsize=11, color='#0D0F14',
                      fontweight='bold', pad=12, loc='left')

        ax2.grid(axis='x', visible=False)

        fig2.tight_layout(pad=1.5)
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────
# 7. FOOTER
# ─────────────────────────────────────────────────
st.markdown("""
<div class="app-footer">
  MedAxis Clinical Intelligence &nbsp;·&nbsp; v2.4.1 &nbsp;·&nbsp;
  For professional use only — not a substitute for clinical judgement
</div>
""", unsafe_allow_html=True)