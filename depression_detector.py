"""
Aplikasi Prediksi Depresi pada Remaja Berusia 10 - 19 Tahun

Model ML yang digunakan:
- Random Forest (terbaik, AUC=1.0, Recall=0.875)
- Decision Tree
- Logistic Regression

Semua model menggunakan pipeline: SimpleImputer(median) + StandardScaler + Classifier
"""

import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="Prediksi Depresi Remaja",
    page_icon="🧠",
    layout="wide"
)

# ============================================================================
# LOAD MODELS
# ============================================================================
@st.cache_resource
def load_models():
    """Load three classification models (cached) - SVM dihilangkan"""
    models = {}
    try:
        models['Random Forest'] = joblib.load("random_forest_with_simple_and_standard.pkl")
        models['Decision Tree'] = joblib.load("decision_tree_with_simple_and_standard.pkl")
        models['Logistic Regression'] = joblib.load("logistic_regression_with_simple_and_standard.pkl")
    except FileNotFoundError as e:
        st.error(f"❌ Model file not found! Please run mtl_stu_train.ipynb first to train and save the models.\n\nError: {e}")
        st.stop()
    return models

models = load_models()

# ============================================================================
# FEATURE NAMES (urutan sesuai training)
# ============================================================================
feature_names = [
    'age', 'daily_social_media_hours', 'sleep_hours',
    'screen_time_before_sleep', 'academic_performance', 'physical_activity',
    'stress_level', 'anxiety_level', 'addiction_level',
    'social_interaction_level_num', 'gender_num', 'platform_usage_num'
]

# ============================================================================
# MAPPING UNTUK INPUT (agar user friendly)
# ============================================================================
social_mapping = {
    "Low (0)": 0,
    "Medium (1)": 1,
    "High (2)": 2
}
gender_mapping = {
    "Female (0)": 0,
    "Male (1)": 1
}
platform_mapping = {
    "Both (0)": 0,
    "Instagram (1)": 1,
    "TikTok (2)": 2
}

# ============================================================================
# SIDEBAR: INFO
# ============================================================================
st.sidebar.header("📖 Tentang Aplikasi")
st.sidebar.info(
    "Aplikasi ini memprediksi **risiko depresi** pada remaja berdasarkan "
    "faktor-faktor seperti penggunaan media sosial, kualitas tidur, tingkat stres, dll.\n\n"
    "**Model yang tersedia:**\n"
    "- Random Forest (Rekomendasi)\n"
    "- Decision Tree\n"
    "- Logistic Regression\n\n"
    "**Output:**\n"
    "- 0 = Tidak terdeteksi depresi\n"
    "- 1 = Terdeteksi depresi (berisiko)\n\n"
    "**Performa terbaik (Random Forest):**\n"
    "- Recall (kelas 1) = 87.5%\n"
    "- Precision = 100%\n"
    "- AUC = 1.0"
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Created by : DPSB** | Final Project AI Engineer Fullstack Bangalore")

# ============================================================================
# HEADER
# ============================================================================
st.title("🧠 Prediksi Risiko Depresi pada Remaja")
st.markdown("Remaja Berusia 10 - 19 Tahun")
st.markdown("Masukkan data remaja untuk memprediksi kemungkinan **depresi** (0 = tidak, 1 = ya)")

# Model selection
model_choice = st.selectbox(
    "Pilih Model Machine Learning:",
    list(models.keys()),
    help="Pilih algoritma yang akan digunakan untuk prediksi"
)

st.markdown("---")

# ============================================================================
# INPUT FORM - Dua kolom
# ============================================================================
st.subheader("🔧 Input Data Remaja")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Usia (tahun)", min_value=10, max_value=19, value=15, step=1)
    daily_social_media_hours = st.number_input("Jam penggunaan media sosial per hari", min_value=0.0, max_value=24.0, value=3.0, step=0.5)
    sleep_hours = st.number_input("Jam tidur per hari", min_value=0.0, max_value=24.0, value=7.0, step=0.5)
    screen_time_before_sleep = st.number_input("Jam layar sebelum tidur", min_value=0.0, max_value=24.0, value=1.0, step=0.5)
    academic_performance = st.number_input("Nilai akademik (0-4)", min_value=0.0, max_value=4.0, value=3.0, step=0.1)
    physical_activity = st.number_input("Jam aktivitas fisik per hari", min_value=0.0, max_value=24.0, value=1.0, step=0.5)

with col2:
    stress_level = st.slider("Tingkat stres (1-10)", min_value=1, max_value=10, value=5)
    anxiety_level = st.slider("Tingkat kecemasan (1-10)", min_value=1, max_value=10, value=5)
    addiction_level = st.slider("Tingkat kecanduan media sosial (1-10)", min_value=1, max_value=10, value=5)

    social_label = st.selectbox("Tingkat interaksi sosial", list(social_mapping.keys()))
    social_interaction_level_num = social_mapping[social_label]

    gender_label = st.selectbox("Jenis kelamin", list(gender_mapping.keys()))
    gender_num = gender_mapping[gender_label]

    platform_label = st.selectbox("Platform media sosial utama", list(platform_mapping.keys()))
    platform_usage_num = platform_mapping[platform_label]

# ============================================================================
# BUAT DATAFRAME INPUT
# ============================================================================
input_data = {
    'age': age,
    'daily_social_media_hours': daily_social_media_hours,
    'sleep_hours': sleep_hours,
    'screen_time_before_sleep': screen_time_before_sleep,
    'academic_performance': academic_performance,
    'physical_activity': physical_activity,
    'stress_level': stress_level,
    'anxiety_level': anxiety_level,
    'addiction_level': addiction_level,
    'social_interaction_level_num': social_interaction_level_num,
    'gender_num': gender_num,
    'platform_usage_num': platform_usage_num
}

input_df = pd.DataFrame([input_data])[feature_names]  # urutkan sesuai feature_names

st.markdown("---")
st.subheader("📊 Ringkasan Input")
st.dataframe(input_df, use_container_width=True)

# ============================================================================
# PREDIKSI (diletakkan SEBELUM Sample Dataset)
# ============================================================================
st.markdown("---")
st.subheader("🎯 Hasil Prediksi")

if st.button("🚀 Prediksi Risiko Depresi", type="primary"):
    model = models[model_choice]
    with st.spinner("Model sedang memproses..."):
        # Prediksi kelas
        prediction = model.predict(input_df)[0]
        # Prediksi probabilitas (jika tersedia)
        proba = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(input_df)[0]  # array [prob_0, prob_1]

        # Tampilkan hasil
        if prediction == 1:
            st.error(f"### ⚠️ **Terdeteksi Risiko Depresi (Kelas 1)**")
        else:
            st.success(f"### ✅ **Tidak Terdeteksi Depresi (Kelas 0)**")

        # Tampilkan probabilitas jika ada
        if proba is not None:
            st.write(f"**Probabilitas:**")
            col1, col2 = st.columns(2)
            col1.metric("Tidak Depresi (0)", f"{proba[0]*100:.1f}%")
            col2.metric("Depresi (1)", f"{proba[1]*100:.1f}%")

        # Visualisasi probabilitas dengan bar chart
        if proba is not None:
            proba_df = pd.DataFrame({"Kelas": ["0 (Tidak)", "1 (Ya)"], "Probabilitas": proba})
            st.bar_chart(proba_df.set_index("Kelas"))

        st.balloons()

# ============================================================================
# TAMPILKAN SELURUH DATA (SCROLLABLE) - DARI CSV (DIPINDAHKAN KE BAWAH HASIL PREDIKSI)
# ============================================================================
st.markdown("---")
st.subheader("📋 Sample Dataset")

try:
    df_full = pd.read_csv("teen_mental_health_df_cleaned.csv")
    # Kolom yang ingin ditampilkan
    columns_to_show = [
        'age', 'gender', 'daily_social_media_hours', 'platform_usage',
        'sleep_hours', 'screen_time_before_sleep', 'academic_performance',
        'physical_activity', 'social_interaction_level', 'stress_level',
        'anxiety_level', 'addiction_level', 'depression_label'
    ]
    # Hanya ambil kolom yang tersedia
    available_cols = [col for col in columns_to_show if col in df_full.columns]
    df_sample = df_full[available_cols]  # semua data, bukan hanya 5
    st.dataframe(df_sample, use_container_width=True, height=200)
except FileNotFoundError:
    st.warning("⚠️ File 'teen_mental_health_df_cleaned.csv' tidak ditemukan. Pastikan file ada di direktori yang sama.")

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.caption("✅ Model Siap Digunakan Namun Masih Dalam Proses Pengembangan")
st.caption("📊 Sumber Data: https://www.kaggle.com/datasets/sunil123kumar/social-media-impact-on-mental-health?resource=download")