import pandas as pd
from preprocessing import preprocess

# LOAD DATA TRAINING
df = pd.read_csv("data/Datapcos.csv")

# PREPROCESSING
hasil = preprocess(df)

# =========================
# DEBUG OUTPUT
# =========================
print("=== TIPE DATA SETELAH PREPROCESSING ===")
print(hasil.dtypes)

print("\n=== JUMLAH NaN PER KOLOM ===")
print(hasil.isna().sum())

# SIMPAN HASIL
hasil.to_csv("debug_preprocessing_train.csv", index=False)

print("\nFile debug_preprocessing_train.csv berhasil dibuat")
