"""Daily Learning Profile — prototipe aplikasi web (Streamlit).

Menjalankan model Linear Regression yang sudah dilatih (model_produktivitas.pkl)
untuk memberi estimasi skor produktivitas belajar harian sebagai bahan refleksi.
"""

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "model_produktivitas.pkl"
MAE = 10.25  # MAE model final pada data test

# Batas berasal dari rentang data latih (lihat log keputusan model).
# "min"/"max"  : batas cakupan model. Di luar ini, estimasi tidak diberikan.
# "warn"       : di atas nilai ini, estimasi tetap diberikan dengan catatan.
FITUR_JAM = {
    "study_hours": {
        "label": "Berapa jam kamu belajar hari ini?",
        "help": "Total waktu belajar: kuliah, belajar mandiri, dan mengerjakan tugas.",
        "min": 0.0, "max": 11.5, "warn": 8.5, "default": 4.5,
    },
    "sleep_hours": {
        "label": "Berapa jam kamu tidur semalam?",
        "help": None,
        "min": 4.0, "max": 10.0, "warn": None, "default": 7.0,
    },
    "screen_time_hours": {
        "label": "Berapa jam total screen time kamu hari ini?",
        "help": "Total waktu di depan layar (HP, laptop, tablet, dll), termasuk media sosial dan game.",
        "min": 1.0, "max": 14.0, "warn": 12.5, "default": 7.0,
    },
    "social_media_hours": {
        "label": "Berapa jam kamu memakai media sosial hari ini?",
        "help": None,
        "min": 0.0, "max": 8.0, "warn": 6.5, "default": 3.0,
    },
    "gaming_hours": {
        "label": "Berapa jam kamu bermain game hari ini?",
        "help": "Di perangkat apa pun (Hp, PC/Laptop, Console, dll).",
        "min": 0.0, "max": 5.5, "warn": 4.5, "default": 1.5,
    },
}


@st.cache_resource
def muat_model():
    return joblib.load(MODEL_PATH)


def periksa_input(nilai):
    """Kembalikan (tidak_valid, di_luar_cakupan, peringatan) sebagai daftar pesan."""
    tidak_valid, di_luar_cakupan, peringatan = [], [], []

    if nilai["study_hours"] + nilai["sleep_hours"] > 24:
        tidak_valid.append("Jam belajar + jam tidur melebihi 24 jam. Mohon isi dengan tepat")

    for kolom, aturan in FITUR_JAM.items():
        x = nilai[kolom]
        if x < aturan["min"] or x > aturan["max"]:
            di_luar_cakupan.append(
                f"{aturan['label']} → {x:g} jam (data model hanya mencakup "
                f"{aturan['min']:g}–{aturan['max']:g} jam)."
            )
        elif aturan["warn"] is not None and x > aturan["warn"]:
            peringatan.append(
                f"Nilai {x:g} jam untuk \"{aturan['label']}\" jarang ditemukan di data, "
                "sehingga estimasi kurang akurat."
            )

    if nilai["social_media_hours"] + nilai["gaming_hours"] > nilai["screen_time_hours"]:
        peringatan.append(
            "Jam media sosial + jam gaming lebih besar dari total screen time. "
            "Coba periksa kembali isianmu."
        )

    return tidak_valid, di_luar_cakupan, peringatan


def prediksi(model, nilai):
    # Urutan kolom diambil dari model sendiri agar selalu sama dengan saat training.
    urutan = list(model.feature_names_in_)
    data = pd.DataFrame([nilai])[urutan]
    return float(model.predict(data)[0])


st.set_page_config(page_title="Daily Learning Profile", page_icon="📘")
st.title("📘 Daily Learning Profile")
st.write(
    "Isi kebiasaanmu hari ini untuk mendapatkan **estimasi skor produktivitas belajar** "
    "sebagai bahan refleksi. Hasil ini bukan diagnosis dan bukan penilaian prestasi."
)

kerja = st.radio(
    "Apakah saat ini kamu bekerja paruh waktu?", ["Tidak", "Ya"], horizontal=True
)

if kerja == "Ya":
    st.info(
        "Model ini hanya dilatih dengan data mahasiswa yang **tidak** bekerja paruh waktu, "
        "jadi estimasinya belum bisa berlaku untukmu. Kamu tetap bisa memakai pertanyaan "
        "di bawah sebagai bahan refleksi pribadi."
    )

with st.form("form_harian"):
    nilai = {}
    for kolom, aturan in FITUR_JAM.items():
        nilai[kolom] = st.number_input(
            aturan["label"], min_value=0.0, max_value=24.0, value=aturan["default"],
            step=0.25, format="%.2f", help=aturan["help"],
        )

    deadline = st.radio(
        "Apakah kamu memiliki deadline tugas dalam waktu dekat?",
        ["Tidak", "Ya"], horizontal=True,
        help="Tentukan sendiri apa arti 'dalam waktu dekat' bagimu.",
    )
    nilai["upcoming_deadline"] = 1 if deadline == "Ya" else 0

    kirim = st.form_submit_button("Lihat estimasi")

if kirim:
    tidak_valid, di_luar_cakupan, peringatan = periksa_input(nilai)

    if kerja == "Ya":
        st.warning("Estimasi tidak ditampilkan karena kamu bekerja paruh waktu (di luar cakupan model).")
    elif tidak_valid:
        for pesan in tidak_valid:
            st.error(f"Periksa kembali isianmu: {pesan}")
    elif di_luar_cakupan:
        st.warning(
            "Estimasi tidak dapat diberikan karena terdapat nilai di luar data yang dipelajari model:"
        )
        for pesan in di_luar_cakupan:
            st.write(f"- {pesan}")
    else:
        try:
            model = muat_model()
        except FileNotFoundError:
            st.error(f"File model `{MODEL_PATH}` tidak ditemukan di folder aplikasi.")
            st.stop()

        skor = min(max(prediksi(model, nilai), 1), 100)
        bawah, atas = max(skor - MAE, 1), min(skor + MAE, 100)

        st.metric("Estimasi skor produktivitas (skala 1–100)", f"{skor:.0f}")
        st.write(
            f"Karena model rata-rata meleset sekitar ±{MAE:.0f} poin, skor sebenarnya "
            f"kemungkinan berada di kisaran **{bawah:.0f}–{atas:.0f}**."
        )
        for pesan in peringatan:
            st.warning(pesan)

        st.caption(
            "Dalam data yang dipelajari model, jam belajar dan jam tidur adalah faktor yang "
            "paling berhubungan dengan skor. Pengaruh media sosial, screen time, gaming, dan "
            "deadline jauh lebih kecil."
        )

with st.expander("Tentang model dan keterbatasannya"):
    st.markdown(
        """
- Model: Linear Regression, dilatih dengan *Ultimate Student Productivity Dataset* (Kaggle).
  Dataset ini belum terverifikasi dan definisi skor produktivitasnya tidak dijelaskan oleh pembuatnya.
- Rata-rata kesalahan model (Mean Absolute Error/MAE) sekitar 10 poin. Skor yang sangat tinggi cenderung diremehkan.
- Kondisi mental tidak diperhitungkan karena belum ada alat ukur yang jelas.
- Prototipe ini hanya berlaku untuk mahasiswa yang tidak bekerja paruh waktu.
- Hasil menunjukkan hubungan dalam data, bukan sebab-akibat. Aplikasi ini bukan alat diagnosis.
"""
    )
