import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# === Judul Halaman ===
st.set_page_config(page_title="Prediksi Harga Sawit", layout="wide")

st.markdown("<h1 style='text-align: center;'>🌴 Prediksi Harga Ekspor & Impor Kelapa Sawit (2012-2025)</h1>", unsafe_allow_html=True)

# === Membaca Data Gabungan ===
# Gantilah path dengan lokasi yang benar di mana data gabungan berada
df = pd.read_csv("data_gabungan_ekspor_impor.csv")  # Pastikan path sesuai

# === Split Data untuk Ekspor ===
X = np.array(df["Tahun"]).reshape(-1, 1)  # Kolom tahun digunakan sebagai fitur
y_ekspor = df["Ekspor"]  # Kolom Ekspor sebagai target untuk prediksi ekspor

# === Model Ekspor ===
model_lr_ekspor = LinearRegression()
model_lr_ekspor.fit(X, y_ekspor)

model_rf_ekspor = RandomForestRegressor(n_estimators=100, random_state=42)
model_rf_ekspor.fit(X, y_ekspor)

# === Model Impor (Manual Input) ===
# Menggunakan input manual untuk data impor
st.subheader("🌴 Prediksi Harga Impor Kelapa Sawit (2012-2025)")
tahun_pilih_impor = st.selectbox("Pilih tahun untuk melihat prediksi impor:", list(range(2012, 2026)), key="tahun_impor")

# Input data impor manual
input_impor = st.number_input(f"Masukkan nilai impor untuk tahun {tahun_pilih_impor} (misalnya dalam USD/ton):", min_value=0)

# === Layout 2 Kolom ===
col1, col2 = st.columns(2)

# ==============================
# BAGIAN 1: Prediksi Ekspor
# ==============================
with col1:
    st.subheader("🌴 Prediksi Harga Ekspor Kelapa Sawit (2012-2025)")
    tahun_pilih_ekspor = st.selectbox("Pilih tahun untuk melihat prediksi ekspor:", list(range(2012, 2026)), key="tahun_ekspor")

    # Prediksi untuk tahun yang dipilih
    tahun_array = np.array([[tahun_pilih_ekspor]])
    pred_lr_ekspor = model_lr_ekspor.predict(tahun_array)[0]
    pred_rf_ekspor = model_rf_ekspor.predict(tahun_array)[0]

    st.write(f"**Hasil Prediksi Tahun {tahun_pilih_ekspor}**")
    st.write(f"Linear Regression: {pred_lr_ekspor:,.2f}")
    st.write(f"Random Forest: {pred_rf_ekspor:,.2f}")

    # Grafik Ekspor
    y_pred_lr_ekspor = model_lr_ekspor.predict(X)
    y_pred_rf_ekspor = model_rf_ekspor.predict(X)

    plt.figure(figsize=(8, 5))
    plt.plot(df["Tahun"], y_ekspor, label="Data Asli", marker="o")
    plt.plot(df["Tahun"], y_pred_lr_ekspor, label="Linear Regression", linestyle="--")
    plt.plot(df["Tahun"], y_pred_rf_ekspor, label="Random Forest", linestyle="--")
    plt.axhline(y=pred_lr_ekspor, color='r', linestyle=':', label=f"Tahun {tahun_pilih_ekspor}")
    plt.title("Perbandingan Prediksi Ekspor Sawit")
    plt.xlabel("Tahun")
    plt.ylabel("Harga (USD/ton)")
    plt.legend()
    st.pyplot(plt)

# ==============================
# BAGIAN 2: Prediksi Impor
# ==============================
with col2:
    st.subheader("🌴 Prediksi Harga Impor Kelapa Sawit (2012-2025)")

    st.write(f"**Hasil Prediksi Tahun {tahun_pilih_impor}**")
    st.write(f"Impor yang dimasukkan untuk tahun {tahun_pilih_impor}: {input_impor:,.2f} USD/ton")

    # Grafik Impor
    plt.figure(figsize=(8, 5))
    plt.plot(df["Tahun"], y_ekspor, label="Data Ekspor", marker="o")
    plt.axvline(x=tahun_pilih_impor, color='g', linestyle=':', label=f"Tahun {tahun_pilih_impor}")
    plt.title("Perbandingan Ekspor dan Impor Sawit")
    plt.xlabel("Tahun")
    plt.ylabel("Harga (USD/ton)")
    plt.legend()
    st.pyplot(plt)
