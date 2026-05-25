
import streamlit as st
import pickle
import numpy as np
import pandas as pd

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Sistem Prediksi Klinis - RS Sehat Sentosa",
    page_icon="🩺",
    layout="wide"
)

# =========================================================
# LOAD MODEL DAN SCALER
# =========================================================
@st.cache_resource
def load_resources():

    try:
        # Model regresi
        with open('model_linear_regression.pkl', 'rb') as file_lr:
            model_lr = pickle.load(file_lr)

        with open('scaler_linear_regression.pkl', 'rb') as file_scaler_lr:
            scaler_lr = pickle.load(file_scaler_lr)

        # Model klasifikasi
        with open('model_naive_bayes_smote.pkl', 'rb') as file_nb:
            model_nb = pickle.load(file_nb)

        with open('scaler_classification.pkl', 'rb') as file_scaler_nb:
            scaler_nb = pickle.load(file_scaler_nb)

        return model_lr, scaler_lr, model_nb, scaler_nb

    except Exception as error:
        st.error(f"Gagal memuat file model/scaler (.pkl): {error}")
        st.stop()

# Memuat resource
model_lr, scaler_lr, model_nb, scaler_nb = load_resources()

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.image(
    "https://cdn-icons-png.flaticon.com/512/8254/8254580.png",
    width=100
)

st.sidebar.title("Navigasi Klinis")

halaman = st.sidebar.radio(
    "Pilih Modul Analisis:",
    [
        "Prediksi Kadar Glukosa (Regresi)",
        "Klasifikasi Risiko Diabetes (Naive Bayes)"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Aplikasi ini digunakan oleh internal tenaga medis "
    "RS Sehat Sentosa untuk menunjang keputusan klinis."
)

# =========================================================
# HALAMAN REGRESI
# =========================================================
if halaman == "Prediksi Kadar Glukosa (Regresi)":

    st.title("📈 Estimasi Kadar Glukosa Darah Pasien")

    st.write(
        "Formulir ini digunakan untuk memprediksi kadar "
        "glukosa darah berdasarkan indikator klinis pasien."
    )

    with st.form("form_regresi"):

        st.subheader("Input Data Klinis Pasien")

        kolom1, kolom2, kolom3 = st.columns(3)

        # -------------------------
        # KOLOM 1
        # -------------------------
        with kolom1:

            age = st.number_input(
                "Usia (Age)",
                min_value=1,
                max_value=120,
                value=40
            )

            pregnancies = st.number_input(
                "Jumlah Kehamilan (Pregnancies)",
                min_value=0,
                max_value=20,
                value=1
            )

            bmi = st.number_input(
                "Body Mass Index (BMI × 100)",
                min_value=1000,
                value=2500,
                help="Contoh: BMI 25.0 → masukkan 2500"
            )

            blood_pressure = st.number_input(
                "Tekanan Darah (Blood Pressure)",
                min_value=40,
                value=80
            )

            hba1c = st.number_input(
                "Kadar HbA1c (×10)",
                min_value=10,
                value=55,
                help="Contoh: HbA1c 5.5 → masukkan 55"
            )

        # -------------------------
        # KOLOM 2
        # -------------------------
        with kolom2:

            ldl = st.number_input(
                "Kadar LDL",
                min_value=10,
                value=100
            )

            hdl = st.number_input(
                "Kadar HDL",
                min_value=10,
                value=50
            )

            triglycerides = st.number_input(
                "Triglycerides",
                min_value=10,
                value=150
            )

            waist = st.number_input(
                "Lingkar Pinggang (Waist)",
                min_value=30,
                value=85
            )

            hip = st.number_input(
                "Lingkar Pinggul (Hip)",
                min_value=30,
                value=95
            )

        # -------------------------
        # KOLOM 3
        # -------------------------
        with kolom3:

            whr = st.number_input(
                "Waist-Hip Ratio (WHR ×100)",
                min_value=10,
                value=89,
                help="Contoh: WHR 0.89 → masukkan 89"
            )

            family_history = st.selectbox(
                "Riwayat Keluarga Diabetes",
                options=[0, 1],
                format_func=lambda x:
                "Tidak Ada (0)" if x == 0 else "Ada (1)"
            )

            diet_type = st.selectbox(
                "Pola Makan (Diet Type)",
                options=[0, 1],
                format_func=lambda x:
                "Sehat (0)" if x == 0 else "Kurang Sehat (1)"
            )

            hypertension = st.selectbox(
                "Riwayat Hipertensi",
                options=[0, 1],
                format_func=lambda x:
                "Tidak (0)" if x == 0 else "Ya (1)"
            )

            medication_use = st.selectbox(
                "Penggunaan Obat-obatan",
                options=[0, 1],
                format_func=lambda x:
                "Tidak (0)" if x == 0 else "Ya (1)"
            )

        tombol_regresi = st.form_submit_button(
            "Hitung Estimasi Glukosa"
        )

    # =====================================================
    # PROSES PREDIKSI REGRESI
    # =====================================================
    if tombol_regresi:

        fitur_regresi = np.array([
            [
                age,
                pregnancies,
                bmi,
                blood_pressure,
                hba1c,
                ldl,
                hdl,
                triglycerides,
                waist,
                hip,
                whr,
                family_history,
                diet_type,
                hypertension,
                medication_use
            ]
        ])

        fitur_scaled = scaler_lr.transform(fitur_regresi)

        hasil_prediksi = model_lr.predict(fitur_scaled)

        st.markdown("---")

        st.metric(
            label="Estimasi Nilai Glukosa Darah",
            value=f"{hasil_prediksi[0]:.2f} mg/dL"
        )

# =========================================================
# HALAMAN KLASIFIKASI
# =========================================================
elif halaman == "Klasifikasi Risiko Diabetes (Naive Bayes)":

    st.title("🩺 Deteksi Dini Risiko Diabetes Pasien")

    st.write(
        "Formulir ini digunakan untuk memprediksi "
        "risiko diabetes pasien menggunakan metode "
        "Gaussian Naive Bayes."
    )

    with st.form("form_klasifikasi"):

        st.subheader("Input Rekam Medis Lengkap")

        kolom1, kolom2, kolom3 = st.columns(3)

        # -------------------------
        # KOLOM 1
        # -------------------------
        with kolom1:

            age = st.number_input(
                "Usia (Age)",
                min_value=1,
                max_value=120,
                value=45
            )

            pregnancies = st.number_input(
                "Jumlah Kehamilan (Pregnancies)",
                min_value=0,
                max_value=20,
                value=2
            )

            bmi = st.number_input(
                "Body Mass Index (BMI ×100)",
                min_value=1000,
                value=2800
            )

            glucose = st.number_input(
                "Kadar Glukosa Darah (Glucose)",
                min_value=10,
                value=140
            )

            blood_pressure = st.number_input(
                "Tekanan Darah (Blood Pressure)",
                min_value=40,
                value=85
            )

        # -------------------------
        # KOLOM 2
        # -------------------------
        with kolom2:

            hba1c = st.number_input(
                "Kadar HbA1c (×10)",
                min_value=10,
                value=60
            )

            ldl = st.number_input(
                "Kadar LDL",
                min_value=10,
                value=120
            )

            hdl = st.number_input(
                "Kadar HDL",
                min_value=10,
                value=45
            )

            triglycerides = st.number_input(
                "Triglycerides",
                min_value=10,
                value=180
            )

            waist = st.number_input(
                "Lingkar Pinggang (Waist)",
                min_value=30,
                value=90
            )

        # -------------------------
        # KOLOM 3
        # -------------------------
        with kolom3:

            hip = st.number_input(
                "Lingkar Pinggul (Hip)",
                min_value=30,
                value=100
            )

            whr = st.number_input(
                "Waist-Hip Ratio (WHR ×100)",
                min_value=10,
                value=90
            )

            family_history = st.selectbox(
                "Riwayat Keluarga Diabetes",
                options=[0, 1],
                format_func=lambda x:
                "Tidak Ada (0)" if x == 0 else "Ada (1)"
            )

            diet_type = st.selectbox(
                "Pola Makan (Diet Type)",
                options=[0, 1],
                format_func=lambda x:
                "Sehat (0)" if x == 0 else "Kurang Sehat (1)"
            )

            hypertension = st.selectbox(
                "Riwayat Hipertensi",
                options=[0, 1],
                format_func=lambda x:
                "Tidak (0)" if x == 0 else "Ya (1)"
            )

            medication_use = st.selectbox(
                "Penggunaan Obat-obatan",
                options=[0, 1],
                format_func=lambda x:
                "Tidak (0)" if x == 0 else "Ya (1)"
            )

        tombol_klasifikasi = st.form_submit_button(
            "Analisis Risiko Diabetes"
        )

    # =====================================================
    # PROSES KLASIFIKASI
    # =====================================================
    if tombol_klasifikasi:

        fitur_klasifikasi = np.array([
            [
                age,
                pregnancies,
                bmi,
                glucose,
                blood_pressure,
                hba1c,
                ldl,
                hdl,
                triglycerides,
                waist,
                hip,
                whr,
                family_history,
                diet_type,
                hypertension,
                medication_use
            ]
        ])

        fitur_scaled = scaler_nb.transform(
            fitur_klasifikasi
        )

        hasil_klasifikasi = model_nb.predict(
            fitur_scaled
        )

        st.markdown("---")

        if hasil_klasifikasi[0] == 1:

            st.error(
                "HASIL ANALISIS: PASIEN BERISIKO "
                "TINGGI DIABETES (Kategori Diabetes)"
            )

            st.markdown(
                "### Rekomendasi Medis\n"
                "- Lakukan pemeriksaan lanjutan.\n"
                "- Jadwalkan tes HbA1c berkala.\n"
                "- Edukasi pola makan sehat.\n"
                "- Tingkatkan aktivitas fisik pasien."
            )

        else:

            st.success(
                "HASIL ANALISIS: PASIEN BERISIKO "
                "RENDAH (Kategori Non-Diabetes)"
            )

            st.markdown(
                "### Rekomendasi Medis\n"
                "- Pertahankan pola hidup sehat.\n"
                "- Kontrol kesehatan rutin.\n"
                "- Jaga pola makan seimbang.\n"
                "- Pertahankan aktivitas fisik."
            )
