import pandas as pd
import joblib
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder

from preprocessing import preprocess
from feature_engineering import buat_tipe_pcos, hitung_skor_keparahan

# LOAD DATA
df = pd.read_csv("data/Datapcos.csv")

# FEATURE ENGINEERING
df["Tipe_PCOS"] = df.apply(buat_tipe_pcos, axis=1)
df["Skor_PCOS"] = df.apply(hitung_skor_keparahan, axis=1)

# PREPROCESSING
X = preprocess(df)

# TARGET
le = LabelEncoder()
y_tipe = le.fit_transform(df["Tipe_PCOS"])
y_skor = df["Skor_PCOS"]

# MODEL
svm = SVC(kernel="rbf", probability=True)
svm.fit(X, y_tipe)

gbr = GradientBoostingRegressor()
gbr.fit(X, y_skor)

# SAVE MODEL
joblib.dump(svm, "model/svm_tipe_pcos.pkl")
joblib.dump(gbr, "model/gbr_keparahan.pkl")
joblib.dump(le, "model/label_encoder.pkl")

print("Training selesai & model tersimpan")
