import pandas as pd
import numpy as np
import os
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# === 1. Pastikan folder models ada ===
os.makedirs('models', exist_ok=True)

# === 2. Fungsi untuk load CSV dengan handling delimiter ===
def load_csv(filepath):
    try:
        # Coba baca normal
        df = pd.read_csv(filepath)
    except pd.errors.ParserError:
        # Jika error, coba pakai delimiter ;
        df = pd.read_csv(filepath, delimiter=';')
    # Hanya ambil kolom pertama 2
    df = df.iloc[:, 0:2]
    df.columns = ['Tahun', 'Harga']
    return df

# === 3. Load Data Ekspor dan Impor ===
export_file = 'ekspor_minyak_kelapa_sawit_2012-2023.csv'
import_file = 'impor_minyak_kelapa_sawit_2012-2023.csv'

if not os.path.exists(export_file) or not os.path.exists(import_file):
    raise FileNotFoundError("❌ File CSV tidak ditemukan! Pastikan file ekspor & impor ada di folder yang sama.")

export_data = load_csv(export_file)
import_data = load_csv(import_file)

# === 4. Persiapan Data (X = Tahun, y = Harga) ===
X_export = export_data[['Tahun']]
y_export = export_data['Harga']

X_import = import_data[['Tahun']]
y_import = import_data['Harga']

# === 5. Split Data untuk Training & Testing ===
X_train_exp, X_test_exp, y_train_exp, y_test_exp = train_test_split(X_export, y_export, test_size=0.2, random_state=42)
X_train_imp, X_test_imp, y_train_imp, y_test_imp = train_test_split(X_import, y_import, test_size=0.2, random_state=42)

# === 6. Buat Model Ekspor ===
model_export_lr = LinearRegression()
model_export_rf = RandomForestRegressor(n_estimators=100, random_state=42)

model_export_lr.fit(X_train_exp, y_train_exp)
model_export_rf.fit(X_train_exp, y_train_exp)

# === 7. Buat Model Impor ===
model_import_lr = LinearRegression()
model_import_rf = RandomForestRegressor(n_estimators=100, random_state=42)

model_import_lr.fit(X_train_imp, y_train_imp)
model_import_rf.fit(X_train_imp, y_train_imp)

# === 8. Evaluasi (Opsional, hanya print hasil) ===
def evaluate(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    print(f"{name} -> R2: {r2:.4f}, MSE: {mse:.4f}")

print("\n=== Evaluasi Model Ekspor ===")
evaluate(model_export_lr, X_test_exp, y_test_exp, "Ekspor LinearRegression")
evaluate(model_export_rf, X_test_exp, y_test_exp, "Ekspor RandomForest")

print("\n=== Evaluasi Model Impor ===")
evaluate(model_import_lr, X_test_imp, y_test_imp, "Impor LinearRegression")
evaluate(model_import_rf, X_test_imp, y_test_imp, "Impor RandomForest")

# === 9. Simpan Model ke Folder models ===
pickle.dump(model_export_lr, open('models/export_lr.pkl', 'wb'))
pickle.dump(model_export_rf, open('models/export_rf.pkl', 'wb'))
pickle.dump(model_import_lr, open('models/import_lr.pkl', 'wb'))
pickle.dump(model_import_rf, open('models/import_rf.pkl', 'wb'))

print("\n✅ Semua model berhasil disimpan di folder 'models'!")
