import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# === Judul Halaman ===
st.set_page_config(page_title="Prediksi Harga Sawit", layout="wide")

st.markdown("<h1 style='text-align: center;'>🌴 Prediksi Harga Ekspor & Impor Kelapa Sawit (2012-2025)</h1>", unsafe_allow_html=True)

# === Data Dummy (Ganti dengan data asli kamu) ===
data = {
    "Tahun": list(range(2012, 2024)),
    "Ekspor": [100, 110, 120, 130, 140, 145, 150, 160, 170, 180, 200, 210],
    "Impor": [50, 55, 57, 60, 62, 63, 64, 66, 68, 70, 72, 74]
}
df = pd.DataFrame(data)

# === Split Data ===
X = np.array(df["Tahun"]).reshape(-1, 1)
y_ekspor = df["Ekspor"]
y_impor = df["Impor"]

# === Model Ekspor ===
model_lr_ekspor = LinearRegression()
model_lr_ekspor.fit(X, y_ekspor)

model_rf_ekspor = RandomForestRegressor(n_estimators=100, random_state=42)
model_rf_ekspor.fit(X, y_ekspor)

# === Model Impor ===
model_lr_impor = LinearRegression()
model_lr_impor.fit(X, y_impor)

model_rf_impor = RandomForestRegressor(n_estimators=100, random_state=42)
model_rf_impor.fit(X, y_impor)

# === Layout 2 Kolom ===
col1, col2 = st.columns(2)

# ==============================
# BAGIAN 1: Prediksi Ekspor
# ==============================
with col1:
    st.subheader("🌴 Prediksi Harga Ekspor Kelapa Sawit (2012-2025)")
    tahun_pilih_ekspor = st.selectbox("Pilih tahun untuk melihat prediksi:", list(range(2012, 2026)), key="tahun_ekspor")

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
    tahun_pilih_impor = st.selectbox("Pilih tahun untuk melihat prediksi:", list(range(2012, 2026)), key="tahun_impor")

    # Prediksi untuk tahun yang dipilih
    tahun_array = np.array([[tahun_pilih_impor]])
    pred_lr_impor = model_lr_impor.predict(tahun_array)[0]
    pred_rf_impor = model_rf_impor.predict(tahun_array)[0]

    st.write(f"**Hasil Prediksi Tahun {tahun_pilih_impor}**")
    st.write(f"Linear Regression: {pred_lr_impor:,.2f}")
    st.write(f"Random Forest: {pred_rf_impor:,.2f}")

    # Grafik Impor
    y_pred_lr_impor = model_lr_impor.predict(X)
    y_pred_rf_impor = model_rf_impor.predict(X)

    plt.figure(figsize=(8, 5))
    plt.plot(df["Tahun"], y_impor, label="Data Asli", marker="o")
    plt.plot(df["Tahun"], y_pred_lr_impor, label="Linear Regression", linestyle="--")
    plt.plot(df["Tahun"], y_pred_rf_impor, label="Random Forest", linestyle="--")
    plt.axhline(y=pred_lr_impor, color='g', linestyle=':', label=f"Tahun {tahun_pilih_impor}")
    plt.title("Perbandingan Prediksi Impor Sawit")
    plt.xlabel("Tahun")
    plt.ylabel("Harga (USD/ton)")
    plt.legend()
    st.pyplot(plt)
