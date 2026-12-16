import joblib
import pandas as pd
import streamlit as st
import sklearn.compose._column_transformer as _ct
from xgboost import XGBRegressor

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Stok Ritel - Nusantara Mart",
    page_icon="📦",
    layout="centered"
)

st.title("📦 Sistem Prediksi Permintaan Stok Ritel")
st.caption("Implementasi Model XGBoost Regressor (CRISP-DM) — Studi Kasus Nusantara Mart")

# Penyesuaian kompatibilitas model scikit-learn 1.6 (Colab) di Python 3.14
if not hasattr(_ct, "_RemainderColsList"):

  class _RemainderColsList(list):
    pass

  _ct._RemainderColsList = _RemainderColsList

# Muat model pipeline dari folder proyek
@st.cache_resource
def load_model():
    prep = joblib.load("preprocessor.joblib")
    model = XGBRegressor()
    model.load_model("xgb_model.json")
    return prep, model

prep, model = load_model()

# Form input parameter bisnis
with st.form("form_prediksi"):
    st.subheader("Parameter Operasional & Pasar")
    col1, col2 = st.columns(2)

    with col1:
        store_id = st.selectbox("Cabang Toko (Store ID)", ["S001", "S002", "S003", "S004", "S005"])
        region = st.selectbox("Wilayah (Region)", ["North", "South", "East", "West"])
        category = st.selectbox(
            "Kategori Produk",
            ["Clothing", "Electronics", "Groceries", "Furniture", "Toys"]
        )
        inventory = st.number_input("Stok Gudang Saat Ini (Unit)", min_value=0, max_value=2000, value=150)
        season = st.selectbox("Musim (Seasonality)", ["Spring", "Summer", "Autumn", "Winter"])

    with col2:
        price = st.number_input("Harga Jual ($)", min_value=1.0, max_value=1000.0, value=50.0, step=0.5)
        comp_price = st.number_input("Harga Kompetitor ($)", min_value=1.0, max_value=1000.0, value=52.0, step=0.5)
        discount = st.slider("Diskon (%)", min_value=0, max_value=50, value=10)
        weather = st.selectbox("Kondisi Cuaca", ["Sunny", "Cloudy", "Rainy", "Snowy"])
        holiday = st.selectbox(
            "Hari Libur / Promo Khusus?",
            options=[0, 1],
            format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)"
        )

    submit = st.form_submit_button("Prediksi Permintaan Harian", use_container_width=True)

# Proses prediksi saat tombol ditekan
if submit:
    input_df = pd.DataFrame([{
        "Store ID": store_id,
        "Region": region,
        "Category": category,
        "Inventory Level": inventory,
        "Price": price,
        "Discount": discount,
        "Holiday/Promotion": holiday,
        "Competitor Pricing": comp_price,
        "Weather Condition": weather,
        "Seasonality": season
    }])

    input_df = prep.transform(input_df)
    prediksi_unit = int(round(float(model.predict(input_df)[0])))
    sisa_stok = inventory - prediksi_unit
    safety_stock = 70  # Buffer mengacu pada margin error evaluasi model (~68.6 unit)

    st.divider()
    st.subheader("Hasil Prediksi & Rekomendasi Inventaris")

    m1, m2, m3 = st.columns(3)
    m1.metric("Estimasi Terjual", f"{prediksi_unit} Unit")
    m2.metric("Proyeksi Sisa Stok", f"{sisa_stok} Unit")
    m3.metric("Batas Aman (Safety Stock)", f"{safety_stock} Unit")

    if sisa_stok < 0:
        rekomendasi_order = abs(sisa_stok) + safety_stock
        st.error(
            f"**Peringatan Stockout!** Stok saat ini diperkirakan kurang **{abs(sisa_stok)} unit**. "
            f"Segera lakukan *restock* minimal **{rekomendasi_order} unit** (termasuk *safety stock*)."
        )
    elif sisa_stok < safety_stock:
        rekomendasi_order = safety_stock - sisa_stok
        st.warning(
            f"**Stok Menipis:** Sisa stok berada di bawah batas aman ({safety_stock} unit). "
            f"Disarankan melakukan pemesanan ulang sebanyak **{rekomendasi_order} unit**."
        )
    else:
        st.success("**Stok Aman:** Persediaan gudang mencukupi untuk memenuhi estimasi permintaan hari ini.")