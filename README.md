# Sistem Prediksi Permintaan Stok Ritel (XGBoost + Streamlit)

Aplikasi web berbasis Streamlit untuk memprediksi permintaan penjualan harian (`Units Sold`) dan memberikan rekomendasi *restock* inventaris berdasarkan pendekatan CRISP-DM.

## Struktur Proyek
- `app.py` : Kode antarmuka pengguna (UI) berbasis Streamlit.
- `model_xgboost_goodfit.joblib` : Model terlatih *Scikit-Learn Pipeline* + *XGBoost Regressor* hasil eksperimen Google Colab.
- `requirements.txt` : Daftar dependensi library Python.

## Cara Menjalankan di Lokal
1. Install dependensi:
   ```bash
   pip install -r requirements.txt