import pandas as pd
from preprocessing import preprocess

# LOAD DATA KUESIONER
df = pd.read_csv("data/KuisionerPCOS.csv")

# DROP KOLOM TIDAK DIPAKAI
df = df.drop(columns=["Cap waktu", "Nama"], errors="ignore")

# RENAME KOLOM (INDO → INGGRIS)
df.rename(columns={
    "Usia": "Age (in Years)",
    "Berat Badan (kg)": "Weight (in Kg)",
    "Tinggi Badan (cm)": "Height (in Cm)",
    "Apa golongan darah Anda?": "Can you tell us your blood group ?",
    "Setelah berapa bulan kamu baru mendapatkan menstrusi?": "After how many months do you get your periods?",
    "Apakah berat badan Anda bertambah akhir-akhir ini?": "Have you gained weight recently?",
    "Apakah Anda memiliki pertumbuhan rambut tubuh/wajah yang berlebihan?": "Do you have excessive body/facial hair growth ?",
    "Apakah Anda melihat kulit Anda menjadi gelap akhir-akhir ini?": "Are you noticing skin darkening recently?",
    "Apakah Anda mengalami kerontokan rambut/penipisan rambut/kebotakan?": "Do have hair loss/hair thinning/baldness ?",
    "Apakah Anda memiliki jerawat / jerawat di wajah / garis rahang Anda?": "Do you have pimples/acne on your face/jawline ?",
    "Apakah Anda sering makan makanan cepat saji secara berturut-turut?": "Do you eat fast food regularly ?",
    "Apakah Anda berolahraga secara teratur?": "Do you exercise on a regular basis ?",
    "Apakah Anda mengalami perubahan suasana hati?": "Do you experience mood swings ?",
    "Apakah menstruasi Anda teratur?": "Are your periods regular ?",
    "Berapa lama menstruasi Anda berlangsung? (Hari)": "How long does your period last ? (in Days)"
}, inplace=True)

# PREPROCESSING
hasil = preprocess(df)

# DEBUG OUTPUT
print("=== TIPE DATA ===")
print(hasil.dtypes)

print("\n=== JUMLAH NaN ===")
print(hasil.isna().sum())

# SIMPAN HASIL
hasil.to_csv("debug_preprocessing_kuisioner.csv", index=False)

print("\nFile debug_preprocessing_kuisioner.csv berhasil dibuat")