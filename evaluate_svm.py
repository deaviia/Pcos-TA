import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

from preprocessing import preprocess
from feature_engineering import buat_tipe_pcos

# =============================
# LOAD DATA TRAINING
# =============================
df = pd.read_csv("data/Datapcos.csv")

# BUAT LABEL TIPE PCOS (RULE-BASED)
df["Tipe_PCOS"] = df.apply(buat_tipe_pcos, axis=1)

# PREPROCESSING
X = preprocess(df)

# ENCODE TARGET
le = joblib.load("model/label_encoder.pkl")
y_true = le.transform(df["Tipe_PCOS"])

# LOAD MODEL
svm = joblib.load("model/svm_tipe_pcos.pkl")

# =============================
# PREDIKSI
# =============================
y_pred = svm.predict(X)

# =============================
# EVALUASI
# =============================
print("=== AKURASI SVM ===")
print(accuracy_score(y_true, y_pred))

print("\n=== CONFUSION MATRIX ===")
print(confusion_matrix(y_true, y_pred))

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_true, y_pred, target_names=le.classes_))
