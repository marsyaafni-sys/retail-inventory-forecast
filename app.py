import joblib
import pandas as pd
import streamlit as st
import sklearn.compose._column_transformer as _ct
from xgboost import XGBRegressor

st.set_page_config(
    page_title="Prediksi Stok Ritel | Nusantara Mart",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: light !important;
        --ink: #1e293b;
        --muted: #64748b;
        --primary: #4f46e5;
        --primary-dark: #3730a3;
        --primary-soft: #eef2ff;
        --line: #e2e8f0;
        --input-bg: #f1f5f9;
        --input-border: #cbd5e1;
    }

    .stApp {
        color-scheme: light !important;
        background: #f8fafc;
        color: var(--ink);
        font-family: 'Segoe UI', sans-serif;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"], footer { visibility: hidden; }
    .block-container { max-width: 1120px; padding-top: 1.5rem; padding-bottom: 4rem; }
    h1, h2, h3 { font-family: 'Segoe UI', sans-serif; color: var(--ink); letter-spacing: -0.035em; }
    p, label, [data-testid="stCaptionContainer"] { color: var(--muted); }

    /* Kartu form utama */
    div[data-testid="stForm"] {
        padding: 1.75rem !important;
        border: 1px solid var(--line) !important;
        border-radius: 16px !important;
        background: #ffffff !important;
    }

    /* Label input */
    div[data-testid="stWidgetLabel"] label,
    div[data-testid="stWidgetLabel"] label p {
        color: var(--muted) !important;
        font-weight: 500;
    }

    /* Kotak dropdown (selectbox) */
    div[data-baseweb="select"] > div {
        background-color: var(--input-bg) !important;
        border: 1px solid var(--input-border) !important;
        border-radius: 10px !important;
        color: var(--ink) !important;
        transition: border-color .15s ease, box-shadow .15s ease, background-color .15s ease;
    }
    div[data-baseweb="select"] > div > div {
        background-color: transparent !important;
    }
    div[data-baseweb="select"] > div:hover {
        border-color: #94a3b8 !important;
    }
    div[data-baseweb="select"] > div:focus-within {
        background-color: #ffffff !important;
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 2px rgba(79, 70, 229, 0.15) !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] svg {
        color: var(--ink) !important;
        fill: var(--ink) !important;
    }

    /* Menu opsi saat dropdown dibuka */
    div[data-baseweb="popover"] > div {
        background-color: #ffffff !important;
        border: 0 !important;
        border-radius: 10px !important;
    }
    div[data-baseweb="popover"] ul[role="listbox"],
    div[data-baseweb="menu"] {
        background-color: #ffffff !important;
        border: 1px solid var(--line) !important;
        border-radius: 10px !important;
        color: var(--ink) !important;
    }
    div[data-baseweb="popover"] li[role="option"] {
        background-color: transparent !important;
        color: var(--ink) !important;
    }
    div[data-baseweb="popover"] li[role="option"]:hover,
    div[data-baseweb="popover"] li[aria-selected="true"] {
        background-color: var(--primary-soft) !important;
        color: var(--primary-dark) !important;
    }

    /* Kotak angka (number_input) & tombol - / + */
    div[data-testid="stNumberInputContainer"] {
        background-color: var(--input-bg) !important;
        border: 1px solid var(--input-border) !important;
        border-radius: 10px !important;
        overflow: hidden;
        transition: border-color .15s ease, box-shadow .15s ease, background-color .15s ease;
    }
    div[data-testid="stNumberInputContainer"]:hover {
        border-color: #94a3b8 !important;
    }
    div[data-testid="stNumberInputContainer"]:focus-within {
        background-color: #ffffff !important;
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 2px rgba(79, 70, 229, 0.15) !important;
    }
    div[data-testid="stNumberInput"] div[data-baseweb="input"],
    div[data-testid="stNumberInput"] div[data-baseweb="base-input"] {
        background-color: var(--input-bg) !important;
        border: 0 !important;
        box-shadow: none !important;
    }
    div[data-testid="stNumberInput"] input {
        background-color: var(--input-bg) !important;
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
        caret-color: var(--ink) !important;
    }
    div[data-testid="stNumberInputContainer"]:focus-within div[data-baseweb="input"],
    div[data-testid="stNumberInputContainer"]:focus-within div[data-baseweb="base-input"],
    div[data-testid="stNumberInputContainer"]:focus-within input {
        background-color: #ffffff !important;
    }
    div[data-testid="stNumberInput"] button,
    button[data-testid="stNumberInputStepDown"],
    button[data-testid="stNumberInputStepUp"] {
        background-color: #e2e8f0 !important;
        color: var(--ink) !important;
        border: 0 !important;
        border-left: 1px solid var(--input-border) !important;
        border-radius: 0 !important;
    }
    div[data-testid="stNumberInput"] button:hover,
    button[data-testid="stNumberInputStepDown"]:hover,
    button[data-testid="stNumberInputStepUp"]:hover {
        background-color: var(--primary-soft) !important;
        color: var(--primary-dark) !important;
    }
    div[data-testid="stNumberInput"] button svg {
        fill: currentColor !important;
        color: inherit !important;
    }

    /* Slider Diskon (garis terisi mengikuti primaryColor di .streamlit/config.toml) */
    div[data-baseweb="slider"] div[role="slider"] {
        background-color: var(--primary) !important;
        border-color: var(--primary) !important;
    }
    div[data-testid="stSliderThumbValue"] {
        color: var(--primary-dark) !important;
        font-weight: 600 !important;
    }

    /* Ikon tooltip (?) */
    div[data-testid="stTooltipIcon"] svg {
        color: var(--muted) !important;
        stroke: var(--muted) !important;
    }

    div.stButton > button, div.stFormSubmitButton > button {
        min-height: 3rem;
        border: 0;
        border-radius: 12px;
        background: var(--primary);
        color: #fff !important;
        font-weight: 700;
        transition: background .2s ease, transform .2s ease;
    }
    div.stButton > button p, div.stFormSubmitButton > button p {
        color: #fff !important;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        background: var(--primary-dark);
        color: #fff !important;
        transform: translateY(-1px);
    }
    div.stButton > button:hover p, div.stFormSubmitButton > button:hover p {
        color: #fff !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line);
        border-radius: 16px;
        background: white;
    }
    [data-testid="stMetric"] {
        padding: 1rem;
        border: 1px solid var(--line);
        border-radius: 14px;
        background: white;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--primary-dark); }
    .brand {
        display: flex;
        align-items: center;
        gap: .7rem;
        margin-bottom: 2rem;
        color: var(--ink);
        font-family: 'Segoe UI', sans-serif;
        font-size: 1.05rem;
        font-weight: 800;
    }
    .brand-icon {
        display: grid;
        width: 2.4rem;
        height: 2.4rem;
        place-items: center;
        border-radius: 12px;
        background: var(--primary-soft);
        font-size: 1.25rem;
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: clamp(2rem, 6vw, 5rem);
        border-radius: 28px;
        background: linear-gradient(120deg, #312e81 0%, #4f46e5 58%, #7c6ee8 100%);
        color: white;
    }
    .hero:after {
        position: absolute;
        top: -8rem;
        right: -4rem;
        width: 25rem;
        height: 25rem;
        border: 1px solid rgba(255,255,255,.14);
        border-radius: 50%;
        box-shadow: 0 0 0 3rem rgba(255,255,255,.04), 0 0 0 6rem rgba(255,255,255,.03);
        content: "";
        z-index: 0;
    }
    .hero > * { position: relative; z-index: 1; }
    .eyebrow {
        display: inline-block;
        margin-bottom: 1rem;
        padding: .4rem .8rem;
        border: 1px solid rgba(255,255,255,.25);
        border-radius: 99px;
        color: #e0e7ff;
        font-size: .82rem;
        font-weight: 700;
        letter-spacing: .04em;
    }
    .hero h1 {
        max-width: 700px;
        margin: 0 0 1rem;
        color: white;
        font-size: clamp(2.4rem, 5vw, 4.1rem);
        line-height: 1.08;
    }
    .hero p {
        max-width: 570px;
        margin: 0;
        color: #eef2ff;
        font-size: 1.08rem;
        line-height: 1.75;
    }
    .section-label {
        margin: 2.5rem 0 1rem;
        color: var(--ink);
        font-family: 'Segoe UI', sans-serif;
        font-size: 1.25rem;
        font-weight: 800;
    }
    .feature {
        min-height: 145px;
        padding: 1.25rem;
        border: 1px solid var(--line);
        border-radius: 16px;
        background: white;
    }
    .feature-icon { font-size: 1.5rem; }
    .feature h3 { margin: .65rem 0 .35rem; font-size: 1rem; }
    .feature p { margin: 0; font-size: .92rem; line-height: 1.55; }
    .page-intro {
        margin-bottom: 1.5rem;
        padding: 1.6rem 1.8rem;
        border: 1px solid var(--line);
        border-radius: 18px;
        background: white;
    }
    .page-intro p { margin-bottom: 0; line-height: 1.6; }
    .result-banner {
        margin: 1rem 0;
        padding: 1.25rem 1.4rem;
        border-radius: 14px;
        background: var(--primary-soft);
        color: var(--primary-dark);
        line-height: 1.65;
    }
    @media (max-width: 640px) {
        .block-container { padding: 1rem 1rem 3rem; }
        .hero { border-radius: 20px; }
        .brand { margin-bottom: 1.25rem; }
        div[data-testid="stForm"] { padding: 1.15rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Compatibility for models saved with scikit-learn 1.6.
if not hasattr(_ct, "_RemainderColsList"):

    class _RemainderColsList(list):
        pass

    _ct._RemainderColsList = _RemainderColsList


@st.cache_resource
def load_model():
    prep = joblib.load("preprocessor.joblib")
    model = XGBRegressor()
    model.load_model("xgb_model.json")
    return prep, model


if "halaman" not in st.session_state:
    st.session_state.halaman = "welcome"

st.markdown(
    '<div class="brand"><span class="brand-icon">📦</span><span>Nusantara Mart <span style="color:#4f46e5">· Insight Stok</span></span></div>',
    unsafe_allow_html=True,
)

if st.session_state.halaman == "welcome":
    st.markdown(
        """
        <section class="hero">
            <span class="eyebrow">PERENCANAAN STOK YANG LEBIH MUDAH</span>
            <h1>Stok tepat, toko berjalan lebih tenang.</h1>
            <p>
                Perkirakan kebutuhan penjualan harian dan dapatkan saran jumlah stok
                yang perlu disiapkan. Cukup masukkan kondisi toko dan produk Anda.
            </p>
        </section>
        <div class="section-label">Bagaimana alat ini membantu?</div>
        """,
        unsafe_allow_html=True,
    )

    feature_columns = st.columns(3)
    features = [
        ("📊", "Perkiraan penjualan", "Lihat estimasi unit produk yang mungkin terjual hari ini."),
        ("📦", "Pantau sisa stok", "Bandingkan perkiraan penjualan dengan stok yang tersedia."),
        ("✅", "Saran lebih jelas", "Ketahui apakah stok cukup atau perlu segera dipesan kembali."),
    ]
    for column, (icon, title, description) in zip(feature_columns, features):
        with column:
            st.markdown(
                f'<div class="feature"><div class="feature-icon">{icon}</div><h3>{title}</h3><p>{description}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<p style="margin:1.5rem 0 1rem">Hasil merupakan estimasi untuk membantu perencanaan, bukan jaminan penjualan.</p>',
        unsafe_allow_html=True,
    )
    if st.button("Mulai prediksi →", type="primary", use_container_width=True):
        st.session_state.halaman = "form"
        st.rerun()

elif st.session_state.halaman == "form":
    st.markdown(
        """
        <div class="page-intro">
            <h1 style="margin:0 0 .5rem">Ceritakan kondisi toko Anda</h1>
            <p>Isi informasi di bawah ini. Kami akan menggunakannya untuk memperkirakan penjualan dan kebutuhan stok harian.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("form_prediksi"):
        st.subheader("Informasi toko dan produk")
        col1, col2 = st.columns(2)

        with col1:
            store_id = st.selectbox("Cabang toko", ["S001", "S002", "S003", "S004", "S005"])
            region = st.selectbox(
                "Wilayah",
                ["North", "South", "East", "West"],
                format_func=lambda value: {
                    "North": "North",
                    "South": "South",
                    "East": "East",
                    "West": "West",
                }[value],
            )
            category = st.selectbox(
                "Kategori produk",
                ["Clothing", "Electronics", "Groceries", "Furniture", "Toys"],
                format_func=lambda value: {
                    "Clothing": "Clothing",
                    "Electronics": "Electronics",
                    "Groceries": "Groceries",
                    "Furniture": "Furniture",
                    "Toys": "Toys",
                }[value],
            )
            inventory = st.number_input(
                "Stok yang tersedia (unit)",
                min_value=0,
                max_value=2000,
                value=150,
                help="Jumlah unit yang saat ini tersedia di gudang.",
            )
            season = st.selectbox(
                "Musim",
                ["Spring", "Summer", "Autumn", "Winter"],
                format_func=lambda value: {
                    "Spring": "Spring",
                    "Summer": "Summer",
                    "Autumn": "Autumn",
                    "Winter": "Winter",
                }[value],
            )

        with col2:
            price = st.number_input(
                "Harga jual ($)", min_value=1.0, max_value=1000.0, value=50.0, step=0.5
            )
            comp_price = st.number_input(
                "Harga produk kompetitor ($)",
                min_value=1.0,
                max_value=1000.0,
                value=52.0,
                step=0.5,
            )
            discount = st.slider("Diskon (%)", min_value=0, max_value=50, value=10)
            weather = st.selectbox(
                "Kondisi cuaca",
                ["Sunny", "Cloudy", "Rainy", "Snowy"],
                format_func=lambda value: {
                    "Sunny": "Sunny",
                    "Cloudy": "Cloudy",
                    "Rainy": "Rainy",
                    "Snowy": "Snowy",
                }[value],
            )
            holiday = st.selectbox(
                "Ada hari libur atau promo khusus?",
                options=[0, 1],
                format_func=lambda value: "Ya" if value == 1 else "Tidak",
            )

        st.caption("Pilih kondisi yang paling sesuai. Harga dimasukkan dalam dolar sesuai data model.")
        submit = st.form_submit_button("Lihat hasil prediksi →", use_container_width=True)

    if submit:
        prep, model = load_model()
        input_df = pd.DataFrame(
            [
                {
                    "Store ID": store_id,
                    "Region": region,
                    "Category": category,
                    "Inventory Level": inventory,
                    "Price": price,
                    "Discount": discount,
                    "Holiday/Promotion": holiday,
                    "Competitor Pricing": comp_price,
                    "Weather Condition": weather,
                    "Seasonality": season,
                }
            ]
        )
        transformed_input = prep.transform(input_df)
        prediksi_unit = int(round(float(model.predict(transformed_input)[0])))
        sisa_stok = inventory - prediksi_unit
        safety_stock = 70
        if sisa_stok < 0:
            rekomendasi_order = abs(sisa_stok) + safety_stock
            status = "kurang"
            pesan = (
                f"Perkiraan stok kurang {abs(sisa_stok)} unit. Pertimbangkan memesan "
                f"minimal {rekomendasi_order} unit, termasuk stok cadangan."
            )
        elif sisa_stok < safety_stock:
            rekomendasi_order = safety_stock - sisa_stok
            status = "menipis"
            pesan = (
                f"Stok tersisa di bawah batas aman. Pertimbangkan memesan "
                f"{rekomendasi_order} unit agar stok kembali ke batas aman."
            )
        else:
            status = "aman"
            pesan = "Stok diperkirakan cukup untuk memenuhi permintaan hari ini."

        st.session_state.hasil = {
            "terjual": prediksi_unit,
            "sisa": sisa_stok,
            "batas_aman": safety_stock,
            "status": status,
            "pesan": pesan,
        }
        st.session_state.halaman = "hasil"
        st.rerun()

elif st.session_state.halaman == "hasil":
    if "hasil" not in st.session_state:
        st.session_state.halaman = "welcome"
        st.rerun()

    hasil = st.session_state.hasil
    st.markdown(
        """
        <div class="page-intro">
            <h1 style="margin:0 0 .5rem">Ringkasan prediksi Anda</h1>
            <p>Berikut perkiraan penjualan dan kondisi stok berdasarkan informasi yang Anda masukkan.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_columns = st.columns(3)
    metric_columns[0].metric("Perkiraan terjual", f"{hasil['terjual']} unit")
    metric_columns[1].metric("Perkiraan sisa stok", f"{hasil['sisa']} unit")
    metric_columns[2].metric("Batas stok aman", f"{hasil['batas_aman']} unit")

    if hasil["status"] == "kurang":
        st.error(f"**Stok berisiko kurang.** {hasil['pesan']}")
    elif hasil["status"] == "menipis":
        st.warning(f"**Stok mulai menipis.** {hasil['pesan']}")
    else:
        st.markdown(
            f'<div class="result-banner"><strong>Stok dalam kondisi aman.</strong> {hasil["pesan"]}</div>',
            unsafe_allow_html=True,
        )

    st.caption(
        "Batas stok aman adalah cadangan 70 unit. Gunakan hasil ini sebagai panduan "
        "dan sesuaikan dengan kondisi operasional toko."
    )
    back_col, home_col = st.columns(2)
    with back_col:
        if st.button("← Ubah data toko", use_container_width=True):
            st.session_state.halaman = "form"
            st.rerun()
    with home_col:
        if st.button("Kembali ke beranda", use_container_width=True):
            st.session_state.halaman = "welcome"
            st.rerun()
