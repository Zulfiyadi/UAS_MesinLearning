"""
ml_core.py
----------
Modul inti untuk memuat model & metadata hasil optimasi (Soal 04), serta
melakukan preprocessing satu baris input pengguna dengan cara yang PERSIS SAMA
seperti saat training (feature engineering + encoding), sebelum dikirim ke
pipeline model untuk prediksi.

Dipakai oleh app_streamlit.py (Soal 05).
"""

import os
import joblib
import pandas as pd
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_student_stroke_model.joblib')
METADATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'model_metadata.joblib')


def load_artifacts():
    """Load pipeline model terbaik + metadata (encoder, definisi bin, metrik)."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(
            "Model belum ditemukan. Jalankan notebook "
            "'uas_ml_stroke_optimasi.ipynb' terlebih dahulu untuk menghasilkan "
            "file di folder models/ sebelum menjalankan aplikasi ini."
        )
    model = joblib.load(MODEL_PATH)
    meta = joblib.load(METADATA_PATH)
    return model, meta


def _safe_encode(series, label_encoder):
    """
    Encode kolom kategorikal dengan LabelEncoder hasil training.
    Kategori yang tidak dikenal (tidak muncul saat training) akan dipetakan
    ke kelas pertama sebagai fallback, supaya aplikasi tidak crash.
    """
    known = set(label_encoder.classes_)
    safe_values = series.astype(str).apply(lambda v: v if v in known else label_encoder.classes_[0])
    return label_encoder.transform(safe_values)


def engineer_and_encode(raw_input: dict, meta: dict) -> pd.DataFrame:
    """
    Ubah satu input mentah (dict dari form Streamlit) menjadi satu baris
    DataFrame siap-prediksi, dengan kolom persis sesuai `meta['selected_features']`.

    raw_input wajib memuat key:
        gender, age, hypertension, heart_disease, ever_married,
        Residence_type, avg_glucose_level, bmi
    """
    df = pd.DataFrame([raw_input])

    # --- Feature engineering (identik dengan notebook) ---
    df['age_group'] = pd.cut(
        df['age'], bins=meta['age_bins'], labels=meta['age_labels']
    ).astype(str)
    df['bmi_category'] = pd.cut(
        df['bmi'], bins=meta['bmi_bins'], labels=meta['bmi_labels']
    ).astype(str)
    df['glucose_category'] = pd.cut(
        df['avg_glucose_level'], bins=meta['glucose_bins'], labels=meta['glucose_labels']
    ).astype(str)
    df['hypertension_heart'] = (df['hypertension'] + df['heart_disease']).clip(upper=1)
    df['age_hypertension'] = df['age'] * df['hypertension']
    df['age_bmi'] = df['age'] * df['bmi']

    # --- Encoding kategorikal pakai LabelEncoder hasil training ---
    for col, le in meta['label_encoders'].items():
        if col in df.columns:
            df[col] = _safe_encode(df[col], le)

    # Ambil hanya fitur yang dipakai model (hasil feature selection Soal 4.1)
    X_row = df[meta['selected_features']]
    return X_row


def predict_risk(raw_input: dict, model=None, meta=None):
    """
    Prediksi risiko stroke untuk satu input pasien/mahasiswa demo.
    Mengembalikan dict: {'prediction': 0/1, 'label': str, 'probability': float}
    """
    if model is None or meta is None:
        model, meta = load_artifacts()

    X_row = engineer_and_encode(raw_input, meta)
    pred = int(model.predict(X_row)[0])

    proba = None
    if hasattr(model, 'predict_proba'):
        proba = float(model.predict_proba(X_row)[0, 1])

    return {
        'prediction': pred,
        'label': 'Berisiko Stroke' if pred == 1 else 'Risiko Rendah',
        'probability': proba,
        'input_features_used': X_row.iloc[0].to_dict()
    }
