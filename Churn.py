# app.py
# =========================================================
# TELCO CUSTOMER CHURN PREDICTION APP - STREAMLIT
# =========================================================

import io
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# =========================
# PAGE CONFIG & GLOBAL STYLE
# =========================
st.set_page_config(
    page_title="Telco Customer Churn Prediction",
    page_icon="📉",
    layout="wide"
)

# ---------- CUSTOM CSS (BRIGHT / PASTEL, NO PLAIN WHITE) ----------
custom_css = """
<style>
/* Global app background (soft gradient, not plain white) */
.stApp {
    background: linear-gradient(135deg, #e0f7fa 0%, #f1f8ff 50%, #ffe0f7 100%);
}

/* Main container */
.main > div {
    padding-top: 1rem;
}

/* Center content and give card feel */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    border-radius: 18px;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #e3f2fd 0%, #e0f7fa 100%);
}

/* Titles */
h1, h2, h3 {
    font-family: "Segoe UI", Roboto, sans-serif;
    color: #0d47a1;
}

/* Info text */
body, p, span {
    font-family: "Segoe UI", Roboto, sans-serif;
}

/* Card style for prediction output */
.pred-card {
    background: rgba(255, 255, 255, 0.85);
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    box-shadow: 0 4px 18px rgba(0,0,0,0.08);
    border: 1px solid rgba(13,71,161,0.08);
}

/* Badge style */
.badge-churn {
    display: inline-block;
    padding: 0.4rem 0.9rem;
    border-radius: 999px;
    background: #ffebee;
    color: #c62828;
    font-weight: 600;
    font-size: 0.9rem;
}
.badge-not-churn {
    display: inline-block;
    padding: 0.4rem 0.9rem;
    border-radius: 999px;
    background: #e8f5e9;
    color: #2e7d32;
    font-weight: 600;
    font-size: 0.9rem;
}

/* Small label text */
.small-label {
    font-size: 0.85rem;
    color: #455a64;
}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)


# =========================
# LOAD MODEL & DATA
# =========================
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df_ = pd.read_csv(path, sep=';')
    return df_


@st.cache_resource
def load_model(path: str):
    with open(path, "rb") as f:
        mdl = pickle.load(f)
    return mdl


# Pastikan file ini berada di direktori yang sama dengan app.py
DATA_PATH = "Churn.csv"
MODEL_PATH = "churn.pkl"

df = load_data(DATA_PATH)
model = load_model(MODEL_PATH)

# Feature yang digunakan untuk prediksi (sesuai permintaan user)
FEATURE_COLS = [
    "gender",
    "isSeniorCitizen",
    "hasPartner",
    "hasDependents",
    "tenure",
    "contractType",
    "phoneService",
    "multipleLines",
    "internetService",
    "onlineSecurity",
    "onlineBackup",
    "deviceProtection",
    "techSupport",
    "streamingTV",
    "streamingMovies",
    "paymentMethod",
    "paperlessBilling",
    "monthlyCharges",
    "totalCharges",
]

# Deteksi tipe kolom numeric & categorical untuk EDA
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "bool"]).columns.tolist()


# =========================
# HELPER FUNCTIONS
# =========================
def show_data_overview(data: pd.DataFrame):
    st.subheader("📂 Data Overview")

    st.markdown("#### 👀 Head")
    st.dataframe(data.head())

    st.markdown("#### 🧱 Shape")
    st.write(f"**Rows:** {data.shape[0]} | **Columns:** {data.shape[1]}")

    st.markdown("#### ℹ️ Info")
    buffer = io.StringIO()
    data.info(buf=buffer)
    s = buffer.getvalue()
    st.text(s)

    st.markdown("#### 📊 Summary Statistics")
    st.dataframe(data.describe(include="all").transpose())


def show_unique_values(data: pd.DataFrame):
    st.subheader("🔍 Unique Values per Column")

    columns_to_show = [
        "gender",
        "isSeniorCitizen",
        "hasPartner",
        "hasDependents",
        "tenure",
        "contractType",
        "phoneService",
        "multipleLines",
        "internetService",
        "onlineSecurity",
        "onlineBackup",
        "deviceProtection",
        "techSupport",
        "streamingTV",
        "streamingMovies",
        "paymentMethod",
        "paperlessBilling",
        "monthlyCharges",
        "totalCharges",
    ]

    for col in columns_to_show:
        if col in data.columns:
            with st.expander(f"📌 {col}"):
                st.write(pd.Series(data[col].unique()).sort_values().reset_index(drop=True))
        else:
            st.warning(f"Kolom **{col}** tidak ditemukan di dataset.")


def show_visualizations(data: pd.DataFrame):
    st.subheader("📈 Visualizations")

    # --- Numeric Distribution ---
    st.markdown("### 1️⃣ Distribution of Numeric Features")
    num_cols = data.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if num_cols:
        sel_num = st.selectbox("Pilih fitur numerik:", num_cols, key="numeric_dist")
        fig_num = px.histogram(
            data,
            x=sel_num,
            color="churn" if "churn" in data.columns else None,
            marginal="box",
            nbins=40,
            opacity=0.85,
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_num.update_layout(
            bargap=0.02,
            plot_bgcolor="rgba(255,255,255,0.7)",
            paper_bgcolor="rgba(255,255,255,0.0)",
        )
        st.plotly_chart(fig_num, use_container_width=True)
    else:
        st.info("Tidak ada kolom numerik yang tersedia untuk distribusi.")

    st.markdown("---")

    # --- Categorical Barplot ---
    st.markdown("### 2️⃣ Barplot Categorical Features")
    cat_cols = data.select_dtypes(include=["object", "bool"]).columns.tolist()
    if cat_cols:
        sel_cat = st.selectbox("Pilih fitur kategorikal:", cat_cols, key="categorical_bar")
        fig_cat = px.histogram(
            data,
            x=sel_cat,
            color="churn" if "churn" in data.columns else None,
            barmode="group",
            opacity=0.9,
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_cat.update_layout(
            xaxis_title=sel_cat,
            yaxis_title="Count",
            plot_bgcolor="rgba(255,255,255,0.7)",
            paper_bgcolor="rgba(255,255,255,0.0)",
        )
        st.plotly_chart(fig_cat, use_container_width=True)
    else:
        st.info("Tidak ada kolom kategorikal yang tersedia untuk barplot.")

    st.markdown("---")

    # --- Churn rate by categorical feature ---
    st.markdown("### 3️⃣ Churn Rate by Categorical Features")
    if "churn" in data.columns:
        sel_cat_churn = st.selectbox(
            "Pilih fitur kategorikal untuk churn rate:",
            [c for c in cat_cols if c != "churn"],
            key="churn_rate_cat"
        )
        if sel_cat_churn:
            temp = (
                data.groupby(sel_cat_churn)["churn"]
                .apply(lambda x: (x == "Yes").mean())
                .reset_index(name="churn_rate")
            )
            temp["churn_rate_percent"] = temp["churn_rate"] * 100
            fig_churn = px.bar(
                temp,
                x=sel_cat_churn,
                y="churn_rate_percent",
                text="churn_rate_percent",
                color=sel_cat_churn,
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig_churn.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_churn.update_layout(
                yaxis_title="Churn Rate (%)",
                xaxis_title=sel_cat_churn,
                uniformtext_minsize=8,
                uniformtext_mode="hide",
                plot_bgcolor="rgba(255,255,255,0.7)",
                paper_bgcolor="rgba(255,255,255,0.0)",
            )
            st.plotly_chart(fig_churn, use_container_width=True)
    else:
        st.info("Kolom **churn** tidak tersedia, tidak bisa menghitung churn rate.")

    st.markdown("---")

    # --- Correlation heatmap ---
    st.markdown("### 4️⃣ Correlation Heatmap (Numerical Features)")
    num_cols_for_corr = data.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if num_cols_for_corr:
        corr = data[num_cols_for_corr].corr()
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="Blues",
            aspect="auto"
        )
        fig_corr.update_layout(
            plot_bgcolor="rgba(255,255,255,0.7)",
            paper_bgcolor="rgba(255,255,255,0.0)",
        )
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("Tidak ada kolom numerik untuk correlation heatmap.")


def make_prediction(df_input: pd.DataFrame) -> np.ndarray:
    """
    Menghasilkan probability churn dari model (array 1D).
    Asumsi: model adalah sklearn pipeline dengan classifier yang memiliki predict_proba,
    dan kelas positif (churn) adalah kolom proba indeks ke-1.
    """
    proba = model.predict_proba(df_input)
    # Ambil probability kelas positif di kolom ke-1
    churn_proba = proba[:, 1]
    return churn_proba


def format_probability(p):
    return round(float(p) * 100, 2)


def get_label_from_proba(p):
    """Logika output: >=0.5 -> Churn, else Not Churn."""
    return "Churn" if p >= 0.5 else "Not Churn"


# =========================
# SIDEBAR MENU
# =========================
st.sidebar.title("📊 Navigation")
menu = st.sidebar.radio(
    "Pilih Menu:",
    ("Exploratory Data Analysis (EDA)", "Customer Churn Prediction")
)


# =========================
# MAIN: EDA
# =========================
if menu == "Exploratory Data Analysis (EDA)":
    st.title("📊 Exploratory Data Analysis - Telco Customer Churn")

    st.markdown(
        """
        <p class="small-label">
        Halaman ini menampilkan overview dataset Telco Customer Churn, unique values, 
        dan berbagai visualisasi untuk memahami pola churn pelanggan.
        </p>
        """,
        unsafe_allow_html=True
    )

    tab1, tab2, tab3 = st.tabs(["🔍 Overview", "🔢 Unique Values", "📈 Visualizations"])

    with tab1:
        show_data_overview(df)

    with tab2:
        show_unique_values(df)

    with tab3:
        show_visualizations(df)


# =========================
# MAIN: PREDICTION
# =========================
elif menu == "Customer Churn Prediction":
    st.title("🤖 Customer Churn Prediction - Telco")

    st.markdown(
        """
        <p class="small-label">
        Gunakan halaman ini untuk melakukan prediksi churn secara individu (manual input) 
        maupun massal melalui upload file CSV.
        </p>
        """,
        unsafe_allow_html=True
    )

    tab_individual, tab_bulk = st.tabs(["👤 Prediksi Individu", "📁 Prediksi File Upload"])

    # ---------- A. Prediksi Individu ----------
    with tab_individual:
        st.subheader("👤 Manual Input Prediction")

        # Ambil nilai unik dari dataset untuk dropdown categorical
        unique_values = {col: sorted(df[col].dropna().unique().tolist()) for col in df.columns}

        with st.form("individual_prediction_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                gender = st.selectbox("gender", unique_values.get("gender", ["Female", "Male"]))
                isSeniorCitizen = st.selectbox(
                    "isSeniorCitizen",
                    unique_values.get("isSeniorCitizen", [0, 1])
                )
                hasPartner = st.selectbox(
                    "hasPartner",
                    unique_values.get("hasPartner", ["Yes", "No"])
                )
                hasDependents = st.selectbox(
                    "hasDependents",
                    unique_values.get("hasDependents", ["Yes", "No"])
                )
                tenure = st.number_input(
                    "tenure",
                    min_value=float(df["tenure"].min()) if "tenure" in df.columns else 0.0,
                    max_value=float(df["tenure"].max()) if "tenure" in df.columns else 100.0,
                    value=float(df["tenure"].median()) if "tenure" in df.columns else 12.0,
                    step=1.0
                )

            with col2:
                contractType = st.selectbox(
                    "contractType",
                    unique_values.get("contractType", ["Month-to-month", "One year", "Two year"])
                )
                phoneService = st.selectbox(
                    "phoneService",
                    unique_values.get("phoneService", ["Yes", "No"])
                )
                multipleLines = st.selectbox(
                    "multipleLines",
                    unique_values.get("multipleLines", ["No", "Yes", "No phone service"])
                )
                internetService = st.selectbox(
                    "internetService",
                    unique_values.get("internetService", ["DSL", "Fiber optic", "No"])
                )
                onlineSecurity = st.selectbox(
                    "onlineSecurity",
                    unique_values.get("onlineSecurity", ["Yes", "No", "No internet service"])
                )

            with col3:
                onlineBackup = st.selectbox(
                    "onlineBackup",
                    unique_values.get("onlineBackup", ["Yes", "No", "No internet service"])
                )
                deviceProtection = st.selectbox(
                    "deviceProtection",
                    unique_values.get("deviceProtection", ["Yes", "No", "No internet service"])
                )
                techSupport = st.selectbox(
                    "techSupport",
                    unique_values.get("techSupport", ["Yes", "No", "No internet service"])
                )
                streamingTV = st.selectbox(
                    "streamingTV",
                    unique_values.get("streamingTV", ["Yes", "No", "No internet service"])
                )
                streamingMovies = st.selectbox(
                    "streamingMovies",
                    unique_values.get("streamingMovies", ["Yes", "No", "No internet service"])
                )
                paymentMethod = st.selectbox(
                    "paymentMethod",
                    unique_values.get(
                        "paymentMethod",
                        [
                            "Electronic check",
                            "Mailed check",
                            "Bank transfer (auto)",
                            "Credit card (auto)"
                        ]
                    )
                )
                paperlessBilling = st.selectbox(
                    "paperlessBilling",
                    unique_values.get("paperlessBilling", ["Yes", "No"])
                )
                monthlyCharges = st.number_input(
                    "monthlyCharges",
                    min_value=float(df["monthlyCharges"].min()) if "monthlyCharges" in df.columns else 0.0,
                    max_value=float(df["monthlyCharges"].max()) if "monthlyCharges" in df.columns else 200.0,
                    value=float(df["monthlyCharges"].median()) if "monthlyCharges" in df.columns else 70.0,
                    step=1.0
                )
                totalCharges = st.number_input(
                    "totalCharges",
                    min_value=float(df["totalCharges"].min()) if "totalCharges" in df.columns else 0.0,
                    max_value=float(df["totalCharges"].max()) if "totalCharges" in df.columns else 10000.0,
                    value=float(df["totalCharges"].median()) if "totalCharges" in df.columns else 2000.0,
                    step=10.0
                )

            submitted = st.form_submit_button("🔮 Predict")

        if submitted:
            # Build input DataFrame sesuai FEATURE_COLS
            input_dict = {
                "gender": [gender],
                "isSeniorCitizen": [isSeniorCitizen],
                "hasPartner": [hasPartner],
                "hasDependents": [hasDependents],
                "tenure": [tenure],
                "contractType": [contractType],
                "phoneService": [phoneService],
                "multipleLines": [multipleLines],
                "internetService": [internetService],
                "onlineSecurity": [onlineSecurity],
                "onlineBackup": [onlineBackup],
                "deviceProtection": [deviceProtection],
                "techSupport": [techSupport],
                "streamingTV": [streamingTV],
                "streamingMovies": [streamingMovies],
                "paymentMethod": [paymentMethod],
                "paperlessBilling": [paperlessBilling],
                "monthlyCharges": [monthlyCharges],
                "totalCharges": [totalCharges],
            }
            input_df = pd.DataFrame(input_dict)

            try:
                proba = make_prediction(input_df)[0]
                label = get_label_from_proba(proba)
                proba_pct = format_probability(proba)

                # Tampilkan hasil dalam card
                st.markdown(
                    f"""
                    <div class="pred-card">
                        <h3>Hasil Prediksi</h3>
                        <p class="small-label">Berikut hasil prediksi berdasarkan input yang kamu masukkan:</p>
                        <hr/>
                        <p>
                            <strong>Status Prediksi:</strong><br/>
                            {'<span class="badge-churn">Churn</span>' if label == 'Churn' else '<span class="badge-not-churn">Not Churn</span>'}
                        </p>
                        <p style="margin-top:0.5rem;">
                            <strong>Probability Churn:</strong><br/>
                            <span style="font-size:1.6rem; font-weight:700; color:#0d47a1;">
                                {proba_pct}%
                            </span>
                        </p>
                        <p class="small-label">
                            Logika: jika probability ≥ 50% maka diklasifikasikan sebagai <strong>Churn</strong>, 
                            jika kurang dari 50% maka <strong>Not Churn</strong>.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            except Exception as e:
                st.error(f"Terjadi error saat melakukan prediksi: {e}")

    # ---------- B. Prediksi File Upload ----------
    with tab_bulk:
        st.subheader("📁 Bulk Prediction via CSV Upload")

        st.markdown(
            """
            Unggah file CSV dengan struktur kolom yang sama dengan data training, 
            khususnya kolom feature berikut:
            """)
        st.code(", ".join(FEATURE_COLS), language="text")

        uploaded_file = st.file_uploader("Upload file CSV untuk prediksi massal", type=["csv"])

        if uploaded_file is not None:
            try:
                user_df = pd.read_csv(uploaded_file)

                st.markdown("### 👀 Preview Data")
                st.dataframe(user_df.head())

                # Cek apakah semua kolom feature ada
                missing_cols = [c for c in FEATURE_COLS if c not in user_df.columns]
                if missing_cols:
                    st.error(f"Kolom berikut tidak ditemukan di file yang diupload: {missing_cols}")
                else:
                    if st.button("🔮 Jalankan Prediksi Massal"):
                        try:
                            X_input = user_df[FEATURE_COLS].copy()
                            probas = make_prediction(X_input)
                            labels = [get_label_from_proba(p) for p in probas]
                            proba_pct_list = [format_probability(p) for p in probas]

                            result_df = user_df.copy()
                            result_df["prediction"] = labels
                            result_df["probability_churn"] = proba_pct_list

                            st.markdown("### ✅ Hasil Prediksi")
                            st.dataframe(result_df.head())

                            # Download button
                            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                            st.download_button(
                                label="📥 Download Hasil Prediksi (CSV)",
                                data=csv_bytes,
                                file_name="churn_predictions.csv",
                                mime="text/csv"
                            )
                        except Exception as e:
                            st.error(f"Terjadi error saat melakukan prediksi massal: {e}")
            except Exception as e:
                st.error(f"Gagal membaca file CSV: {e}")
        else:
            st.info("Silakan upload file CSV untuk melakukan prediksi massal.")


# =========================
# END OF FILE
# =========================
if __name__ == "__main__":
    # Streamlit akan mengabaikan ini, tapi aman jika file di-run sebagai script biasa.
    pass
