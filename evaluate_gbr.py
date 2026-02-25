import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import joblib

from preprocessing import preprocess
from feature_engineering import hitung_skor_keparahan

# =============================
# LOAD DATA
# =============================
df = pd.read_csv("data/Datapcos.csv")

# HITUNG SKOR ASLI
df["Skor_PCOS"] = df.apply(hitung_skor_keparahan, axis=1)

# PREPROCESSING
X = preprocess(df)
y_true = df["Skor_PCOS"]

# LOAD MODEL
gbr = joblib.load("model/gbr_keparahan.pkl")

# =============================
# PREDIKSI
# =============================
y_pred = gbr.predict(X)

# =============================
# EVALUASI
# =============================
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print("=== EVALUASI GRADIENT BOOSTING ===")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
