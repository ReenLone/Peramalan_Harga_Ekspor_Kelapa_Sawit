import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

# === Konfigurasi Halaman ===
st.set_page_config(page_title="Prediksi Harga Sawit", layout="wide")

st.markdown("<h1 style='text-align: center;'>🌴 Prediksi Harga Ekspor Kelapa Sawit (2012-2035)</h1>", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load data dari CSV"""
    try:
        df = pd.read_csv("dataset_sawit_2012_2035.csv")
        return df, True, "Data berhasil dimuat"
    except FileNotFoundError:
        return None, False, "File 'dataset_sawit_2012_2035.csv' tidak ditemukan!"
    except Exception as e:
        return None, False, f"Error membaca file: {str(e)}"

@st.cache_data
def train_models(X, y):
    """Training models dengan multiple features"""
    # Linear Regression
    lin_reg = LinearRegression()
    lin_reg.fit(X, y)
    
    # Random Forest
    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_reg.fit(X, y)
    
    return lin_reg, rf_reg

def main():
    # Load data
    df, success, message = load_data()
    
    if not success:
        st.error(f"❌ {message}")
        st.write("**Pastikan:**")
        st.write("1. File 'dataset_sawit_2012_2035.csv' ada di direktori yang sama")
        st.write("2. File memiliki kolom: 'Tahun', 'Ekspor', 'Harga_Oil', 'Kurs_USD'")
        
        st.subheader("💡 Contoh Format CSV:")
        st.code("""Tahun,Ekspor,Harga_Oil,Kurs_USD
2012,140000,80.5,9500
2013,142000,82.1,9700
...
2035,175000,95.2,16500""", language="csv")
        return
    
    # Cek kolom yang diperlukan
    required_cols = ['Tahun', 'Ekspor', 'Harga_Oil', 'Kurs_USD']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        st.error(f"❌ Kolom yang hilang: {missing_cols}")
        st.write(f"**Kolom yang ada:** {list(df.columns)}")
        return
    
    # Tampilkan info dataset
    st.success(f"✅ Dataset berhasil dimuat! ({len(df)} baris data)")
    
    # Debug info
    with st.expander("🔍 Info Dataset"):
        st.write("**Kolom dalam dataset:**", list(df.columns))
        st.write("**Rentang tahun:**", f"{df['Tahun'].min()} - {df['Tahun'].max()}")
        st.write("**Sample data awal:**")
        st.dataframe(df.head())
        st.write("**Sample data akhir:**")
        st.dataframe(df.tail())
        st.write("**Statistik deskriptif:**")
        st.dataframe(df[required_cols].describe())
    
    # Pisahkan data historis (untuk training) dan future (untuk prediksi)
    hist_df = df[df["Tahun"] <= 2025].copy()
    future_df = df[df["Tahun"] > 2025].copy()
    
    st.write(f"📊 **Data Historis (Training):** {len(hist_df)} tahun ({hist_df['Tahun'].min()}-{hist_df['Tahun'].max()})")
    st.write(f"📈 **Data Future (Prediksi):** {len(future_df)} tahun ({future_df['Tahun'].min()}-{future_df['Tahun'].max()})")
    
    if len(hist_df) == 0:
        st.error("❌ Tidak ada data historis (tahun ≤ 2025) untuk training model!")
        return
    
    # Persiapan fitur untuk training menggunakan data historis
    features = ['Tahun', 'Harga_Oil', 'Kurs_USD']
    X_hist = hist_df[features].values
    y_hist = hist_df['Ekspor'].values
    
    # Training models
    with st.spinner("🔄 Training models dengan data dari dataset..."):
        lin_reg, rf_reg = train_models(X_hist, y_hist)
    
    st.success("✅ Model berhasil di-training!")
    
    # Prediksi untuk data historis (untuk evaluasi)
    hist_df = hist_df.copy()
    hist_df['Pred_LinReg'] = lin_reg.predict(X_hist)
    hist_df['Pred_RF'] = rf_reg.predict(X_hist)
    
    # Prediksi untuk data future menggunakan features dari dataset
    if len(future_df) > 0:
        X_future = future_df[features].values
        future_df = future_df.copy()
        future_df['Pred_LinReg'] = lin_reg.predict(X_future)
        future_df['Pred_RF'] = rf_reg.predict(X_future)
        

    
    # Gabungkan data historis dan future
    full_df = pd.concat([hist_df, future_df], ignore_index=True)
    
    # === Interface ===
    st.subheader("📊 Grafik Prediksi Ekspor Kelapa Sawit")
    
    col1, col2 = st.columns([1, 4])
    
    with col1:
        st.write("**Pilihan Tampilan:**")
        show_actual = st.checkbox("Data Aktual", value=True)
        show_lr = st.checkbox("Prediksi LinReg", value=True)
        show_rf = st.checkbox("Prediksi RF", value=True)
        show_features = st.checkbox("Tampilkan Features", value=False)
        
        st.write("**Tahun untuk Detail:**")
        tahun_pilih = st.selectbox("Pilih tahun:", 
                                 sorted(full_df['Tahun'].unique()), 
                                 index=len(hist_df))
        
        # Model info
        st.write("**Model Info:**")
        if hasattr(rf_reg, 'feature_importances_'):
            st.write("Feature Importance (RF):")
            for feat, imp in zip(features, rf_reg.feature_importances_):
                st.write(f"- {feat}: {imp:.3f}")
    
    with col2:
        # Membuat grafik utama
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Plot data aktual (historis dengan nilai Ekspor)
        if show_actual:
            hist_with_ekspor = hist_df[hist_df['Ekspor'].notna()]
            if len(hist_with_ekspor) > 0:
                ax.plot(hist_with_ekspor["Tahun"], hist_with_ekspor["Ekspor"], 
                       marker="o", linewidth=3, markersize=8, 
                       label="Ekspor Aktual", color="black", zorder=5)
        
        # Plot prediksi Linear Regression (continuous)
        if show_lr:
            ax.plot(full_df["Tahun"], full_df["Pred_LinReg"], 
                   marker="o", linewidth=2, markersize=5,
                   label="Prediksi LinReg", color="blue")
        
        # Plot prediksi Random Forest (continuous) 
        if show_rf:
            ax.plot(full_df["Tahun"], full_df["Pred_RF"], 
                   marker="s", linewidth=2, markersize=5,
                   label="Prediksi RF", color="green")
        
        # Garis pemisah historis vs future
        if len(future_df) > 0:
            boundary = hist_df['Tahun'].max() + 0.5
            ax.axvline(x=boundary, color='gray', linestyle='--', alpha=0.7, linewidth=2)
            ax.text(boundary, ax.get_ylim()[1]*0.95, 'Proyeksi', rotation=90, 
                    ha='right', va='top', fontsize=12, alpha=0.8)
        
        # Highlight tahun yang dipilih
        tahun_data = full_df[full_df['Tahun'] == tahun_pilih]
        if not tahun_data.empty:
            row = tahun_data.iloc[0]
            
            # Jika ada data aktual
            if 'Ekspor' in row and pd.notna(row['Ekspor']):
                ax.scatter([tahun_pilih], [row['Ekspor']], 
                          color="red", s=200, zorder=15, 
                          label=f"Aktual {tahun_pilih}")
            
            # Highlight prediksi
            if show_lr and 'Pred_LinReg' in row:
                ax.scatter([tahun_pilih], [row['Pred_LinReg']], 
                          color="red", s=150, zorder=15, marker='D',
                          edgecolor='white', linewidth=2)
            
            if show_rf and 'Pred_RF' in row:
                ax.scatter([tahun_pilih], [row['Pred_RF']], 
                          color="orange", s=150, zorder=15, marker='^',
                          edgecolor='white', linewidth=2)
        
        # Styling
        ax.set_title("Ekspor Sawit: Data Historis + Proyeksi (Dataset Lengkap)", 
                    fontsize=16, fontweight="bold", pad=20)
        ax.set_xlabel("Tahun", fontsize=14, fontweight="bold")
        ax.set_ylabel("Ekspor (USD/ton)", fontsize=14, fontweight="bold")
        
        ax.grid(True, alpha=0.4, linestyle="--")
        ax.legend(loc="upper left", fontsize=10, framealpha=0.9)
        
        ax.set_xlim(full_df['Tahun'].min()-0.5, full_df['Tahun'].max()+0.5)
        ax.set_ylim(full_df[['Ekspor', 'Pred_LinReg', 'Pred_RF']].min().min() * 0.95, 
                   full_df[['Ekspor', 'Pred_LinReg', 'Pred_RF']].max().max() * 1.05)
        ax.tick_params(axis='x', rotation=45)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:,.0f}'))
        
        plt.tight_layout()
        st.pyplot(fig)
    
    # Plot features jika dipilih
    if show_features:
        st.subheader("📈 Grafik Features dari Dataset")
        
        fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Harga Oil
        ax1.plot(full_df['Tahun'], full_df['Harga_Oil'], 
                marker='o', linewidth=2, color='brown', label='Harga Oil')
        ax1.set_title("Harga Minyak dari Dataset")
        ax1.set_ylabel("USD per barrel")
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Kurs USD
        ax2.plot(full_df['Tahun'], full_df['Kurs_USD'], 
                marker='s', linewidth=2, color='purple', label='Kurs USD')
        ax2.set_title("Kurs USD/IDR dari Dataset")
        ax2.set_xlabel("Tahun")
        ax2.set_ylabel("IDR per USD")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Format y-axis
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:,.0f}'))
        
        plt.tight_layout()
        st.pyplot(fig2)
    
    # === Detail tahun yang dipilih ===
    st.subheader(f"📊 Detail Tahun {tahun_pilih}")
    
    tahun_data = full_df[full_df['Tahun'] == tahun_pilih]
    
    if not tahun_data.empty:
        row = tahun_data.iloc[0]
        
        # Tampilkan semua data untuk tahun tersebut
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Tahun", int(row['Tahun']))
            if 'Ekspor' in row and pd.notna(row['Ekspor']):
                st.metric("Ekspor Aktual", f"{row['Ekspor']:,.0f}")
        
        with col2:
            st.metric("Harga Oil", f"${row['Harga_Oil']:.1f}")
            
        with col3:
            st.metric("Kurs USD", f"Rp {row['Kurs_USD']:,.0f}")
            
        with col4:
            st.metric("Pred LinReg", f"{row['Pred_LinReg']:,.0f}")
        
        with col5:
            st.metric("Pred RF", f"{row['Pred_RF']:,.0f}")
    
    # === Tabel lengkap ===
    st.subheader("📋 Tabel Data Lengkap")
    
    # Pilih kolom untuk ditampilkan
    display_cols = ['Tahun', 'Harga_Oil', 'Kurs_USD', 'Ekspor', 'Pred_LinReg', 'Pred_RF']
    
    display_data = full_df[display_cols].copy()
    
    # Format untuk tampilan yang lebih baik
    for col in ['Ekspor', 'Pred_LinReg', 'Pred_RF']:
        if col in display_data.columns:
            display_data[col] = display_data[col].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "-")
    
    display_data['Harga_Oil'] = display_data['Harga_Oil'].apply(lambda x: f"${x:.1f}" if pd.notna(x) else "-")
    display_data['Kurs_USD'] = display_data['Kurs_USD'].apply(lambda x: f"Rp {x:,.0f}" if pd.notna(x) else "-")
    
    st.dataframe(display_data, use_container_width=True)
    
    # === Model Performance ===
    with st.expander("📈 Model Performance & Analysis"):
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        
        # Evaluasi hanya pada data historis yang memiliki nilai aktual
        hist_with_actual = hist_df[hist_df['Ekspor'].notna()]
        
        if len(hist_with_actual) > 0:
            actual = hist_with_actual['Ekspor'].values
            pred_lr = hist_with_actual['Pred_LinReg'].values
            pred_rf = hist_with_actual['Pred_RF'].values
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Linear Regression Performance:**")
                st.write(f"- R² Score: {r2_score(actual, pred_lr):.4f}")
                st.write(f"- MAE: {mean_absolute_error(actual, pred_lr):,.0f}")
                st.write(f"- RMSE: {np.sqrt(mean_squared_error(actual, pred_lr)):,.0f}")
                
                st.write("**Koefisien:**")
                for feat, coef in zip(features, lin_reg.coef_):
                    st.write(f"- {feat}: {coef:.2e}")
            
            with col2:
                st.write("**Random Forest Performance:**")
                st.write(f"- R² Score: {r2_score(actual, pred_rf):.4f}")
                st.write(f"- MAE: {mean_absolute_error(actual, pred_rf):,.0f}")
                st.write(f"- RMSE: {np.sqrt(mean_squared_error(actual, pred_rf)):,.0f}")
                
                st.write("**Feature Importance:**")
                for feat, imp in zip(features, rf_reg.feature_importances_):
                    st.write(f"- {feat}: {imp:.3f}")
        
        # Info dataset
        st.write("**Dataset Info:**")
        st.write(f"- Total Data Points: {len(full_df)}")
        st.write(f"- Training Data: {len(hist_df)} ({hist_df['Tahun'].min()}-{hist_df['Tahun'].max()})")
        if len(future_df) > 0:
            st.write(f"- Prediction Data: {len(future_df)} ({future_df['Tahun'].min()}-{future_df['Tahun'].max()})")
        st.write(f"- Features Used: {features}")

if __name__ == "__main__":
    main()