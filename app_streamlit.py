"""
app_streamlit.py
-----------------
Aplikasi dashboard skrining risiko stroke (Soal 05 - UAS Pembelajaran Mesin).
Model backend: hasil optimasi KNN/Naive Bayes/SVM dari notebook
`uas_ml_stroke_optimasi.ipynb` (Soal 03 & 04).

Jalankan dengan:
    streamlit run app_streamlit.py
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from ml_core import load_artifacts, predict_risk  # noqa: E402

# ------------------------------------------------------------------
# Konfigurasi halaman
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Skrining Risiko Stroke",
    page_icon="🩺",
    layout="wide"
)

sns.set_style('whitegrid')

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'healthcare-dataset-stroke-data.csv')


@st.cache_resource
def get_model_and_meta():
    return load_artifacts()


@st.cache_data
def get_dataset():
    return pd.read_csv(DATA_PATH)


# ------------------------------------------------------------------
# Header & disclaimer
# ------------------------------------------------------------------
st.title("🩺 Dashboard Skrining Risiko Stroke")
st.caption("UAS Pembelajaran Mesin — Optimasi KNN, Naive Bayes, dan SVM")

st.warning(
    "⚠️ **Disclaimer:** Aplikasi ini adalah *decision support* untuk deteksi dini, "
    "**bukan alat diagnosis atau keputusan medis final**. Hasil prediksi harus selalu "
    "dikonfirmasi oleh tenaga medis profesional."
)

try:
    model, meta = get_model_and_meta()
    model_ready = True
except FileNotFoundError as e:
    model_ready = False
    st.error(str(e))

tab_dashboard, tab_predict, tab_model_info = st.tabs(
    ["📊 Dashboard Data", "🔮 Prediksi Risiko", "🧠 Info Model"]
)

# ------------------------------------------------------------------
# TAB 1 — Dashboard Data
# ------------------------------------------------------------------
with tab_dashboard:
    st.subheader("Ringkasan Dataset")
    try:
        df = get_dataset()
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Jumlah Baris", f"{df.shape[0]:,}")
        col2.metric("Jumlah Fitur Asli", f"{df.shape[1] - 1}")
        col3.metric("Kasus Stroke", f"{int(df['stroke'].sum())}")
        col4.metric("Persentase Stroke", f"{df['stroke'].mean()*100:.1f}%")

        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(5, 4))
            counts = df['stroke'].value_counts().sort_index()
            ax.pie(counts, labels=['Tidak Stroke', 'Stroke'], autopct='%1.1f%%',
                   colors=['#2196F3', '#F44336'], startangle=90)
            ax.set_title('Distribusi Kelas Target')
            st.pyplot(fig)

        with c2:
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.histplot(data=df, x='age', hue='stroke', bins=30, kde=True,
                         palette=['#2196F3', '#F44336'], ax=ax)
            ax.set_title('Distribusi Usia berdasarkan Status Stroke')
            st.pyplot(fig)

        st.markdown("##### Contoh Data")
        st.dataframe(df.head(10), use_container_width=True)

    except FileNotFoundError:
        st.info(
            "File dataset `data/healthcare-dataset-stroke-data.csv` tidak ditemukan. "
            "Dashboard data dilewati, tapi tab Prediksi tetap bisa dipakai."
        )

# ------------------------------------------------------------------
# TAB 2 — Form Prediksi
# ------------------------------------------------------------------
with tab_predict:
    st.subheader("Form Input Data Pasien")

    if not model_ready:
        st.error("Model belum siap. Jalankan notebook Soal 03/04 terlebih dahulu.")
    else:
        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)

            with c1:
                gender = st.selectbox("Jenis Kelamin", ["Male", "Female", "Other"])
                age = st.number_input("Usia (tahun)", min_value=0, max_value=120, value=45)
                ever_married = st.selectbox("Status Menikah", ["Yes", "No"])

            with c2:
                hypertension = st.selectbox("Hipertensi", [0, 1], format_func=lambda x: "Ya" if x == 1 else "Tidak")
                heart_disease = st.selectbox("Penyakit Jantung", [0, 1], format_func=lambda x: "Ya" if x == 1 else "Tidak")
                residence_type = st.selectbox("Tipe Tempat Tinggal", ["Urban", "Rural"])

            with c3:
                avg_glucose_level = st.number_input("Rata-rata Kadar Glukosa (mg/dL)", min_value=40.0, max_value=350.0, value=100.0, step=0.1)
                bmi = st.number_input("BMI (Indeks Massa Tubuh)", min_value=10.0, max_value=80.0, value=24.0, step=0.1)

            st.caption(
                "Catatan: hanya fitur di atas yang digunakan oleh model terbaik hasil "
                "seleksi fitur (Soal 4.1) — lihat detail di tab 'Info Model'."
            )
            submitted = st.form_submit_button("🔍 Prediksi Risiko", use_container_width=True)

        if submitted:
            raw_input = {
                'gender': gender, 'age': age, 'hypertension': hypertension,
                'heart_disease': heart_disease, 'ever_married': ever_married,
                'Residence_type': residence_type, 'avg_glucose_level': avg_glucose_level,
                'bmi': bmi
            }
            result = predict_risk(raw_input, model, meta)

            st.divider()
            if result['prediction'] == 1:
                st.error(f"### ⚠️ Hasil: {result['label']}")
            else:
                st.success(f"### ✅ Hasil: {result['label']}")

            if result['probability'] is not None:
                st.metric("Estimasi Probabilitas Risiko Stroke", f"{result['probability']*100:.1f}%")
                st.progress(min(max(result['probability'], 0.0), 1.0))

            st.info(
                "Hasil ini adalah estimasi statistik berbasis data historis, **bukan diagnosis**. "
                "Segera konsultasikan ke dokter atau fasilitas kesehatan untuk pemeriksaan lanjutan, "
                "terutama jika terdapat gejala neurologis akut (mis. mati rasa mendadak, bicara pelo, "
                "sakit kepala hebat mendadak)."
            )

# ------------------------------------------------------------------
# TAB 3 — Info Model
# ------------------------------------------------------------------
with tab_model_info:
    st.subheader("Informasi Model")
    if model_ready:
        c1, c2 = st.columns(2)
        c1.metric("Model Terbaik", meta['model_name'])
        c2.metric("F1-macro (Test Set)", f"{meta['metrics']['f1_macro']:.4f}")
        st.metric("Balanced Accuracy (Test Set)", f"{meta['metrics']['balanced_accuracy']:.4f}")

        st.markdown("##### Fitur yang Digunakan Model (hasil Feature Selection — Mutual Information)")
        st.write(meta['selected_features'])

        st.markdown("##### Ringkasan Metodologi")
        st.markdown(
            """
            - **Preprocessing:** imputasi missing value, penghapusan outlier BMI, feature
              engineering (kategori usia/BMI/glukosa, interaksi usia-hipertensi), encoding kategorikal.
            - **Penanganan imbalance:** SMOTE (diterapkan hanya pada data train, dalam pipeline,
              untuk menghindari data leakage).
            - **Optimasi:** GridSearchCV + Stratified K-Fold Cross-Validation, scoring `macro-F1`.
            - **Evaluasi:** macro-F1, balanced accuracy, ROC-AUC, confusion matrix, serta uji
              stabilitas dengan Repeated Stratified K-Fold.
            """
        )

        st.markdown("##### Batasan Model")
        st.markdown(
            """
            - Model dilatih pada data historis yang **tidak merepresentasikan seluruh populasi**;
              performa di dunia nyata bisa berbeda.
            - Data target sangat timpang (~95% vs 5%), sehingga model tetap berpotensi melewatkan
              sebagian kasus stroke (*false negative*) meski sudah dioptimasi.
            - Aplikasi ini **hanya untuk deteksi dini / dukungan keputusan**, bukan pengganti
              pemeriksaan medis profesional.
            """
        )
    else:
        st.error("Model belum siap. Jalankan notebook Soal 03/04 terlebih dahulu.")
