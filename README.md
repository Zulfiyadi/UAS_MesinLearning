# UAS Pembelajaran Mesin — Optimasi Prediksi Risiko Stroke

Project lanjutan dari UTS. Model wajib: **KNN, Naive Bayes, SVM**.

## Struktur Folder

```
├─ data/
│  └─ healthcare-dataset-stroke-data.csv
├─ notebooks/
│  └─ uas_ml_stroke_optimasi.ipynb     # Soal 03 (baseline) + Soal 04 (optimasi)
├─ src/
│  └─ ml_core.py                       # preprocessing + fungsi prediksi (dipakai app)
├─ models/                             # dihasilkan otomatis setelah notebook dijalankan
│  ├─ best_student_stroke_model.joblib
│  └─ model_metadata.joblib
├─ app_streamlit.py                    # Soal 05 - dashboard aplikasi
├─ requirements.txt
└─ README.md
```

## Cara Menjalankan

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. **Jalankan notebook terlebih dahulu** (`notebooks/uas_ml_stroke_optimasi.ipynb`) dari awal sampai
   akhir. Ini akan membuat folder `models/` berisi model terbaik + metadata (encoder, definisi fitur,
   metrik). Isi nama & NIM di cell judul sebelum submit.

3. Jalankan aplikasi:
   ```
   streamlit run app_streamlit.py
   ```
   Aplikasi akan terbuka di browser (default `http://localhost:8501`).

## Catatan Penting

- Model dipilih otomatis berdasarkan **F1-macro tertinggi** hasil optimasi di notebook — cek kembali
  bagian "4.7 Kesimpulan Model Terbaik" di notebook untuk argumentasi lengkapnya sebelum submit laporan.
- Aplikasi ini adalah **decision support**, bukan alat diagnosis final (sesuai ketentuan soal).
- Bagian yang masih perlu dilengkapi terpisah: **Soal 01** (esai problem framing + literatur) dan
  **Soal 02** (dokumentasi data dictionary & etika secara tertulis) serta laporan akhir & presentasi
  (Soal 05).
