import pandas as pd
import numpy as np

YES_NO_MAP = {
    "yes": 1, "no": 0,
    "ya": 1, "tidak": 0,
    "y": 1, "n": 0
}

BLOOD_MAP = {
    "A": 0,
    "B": 1,
    "AB": 2,
    "O": 3
}

FEATURE_COLUMNS = [
    "Age (in Years)",
    "Weight (in Kg)",
    "Height (in Cm)",
    "Can you tell us your blood group ?",
    "After how many months do you get your periods?",
    "Have you gained weight recently?",
    "Do you have excessive body/facial hair growth ?",
    "Are you noticing skin darkening recently?",
    "Do have hair loss/hair thinning/baldness ?",
    "Do you have pimples/acne on your face/jawline ?",
    "Do you eat fast food regularly ?",
    "Do you exercise on a regular basis ?",
    "Do you experience mood swings ?",
    "Are your periods regular ?",
    "How long does your period last ? (in Days)"
]

def preprocess(df):
    df = df.copy()

    # =========================
    # 1. NORMALISASI TEKS (HANYA OBJECT)
    # =========================
    obj_cols = df.select_dtypes(include=["object"]).columns

    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip().str.lower()

    # =========================
    # 2. MAP YES / NO
    # =========================
    for col in obj_cols:
        df[col] = df[col].map(YES_NO_MAP).fillna(df[col])

    # =========================
    # 3. MAP GOLONGAN DARAH (AMAN)
    # =========================
    col_blood = "Can you tell us your blood group ?"
    if col_blood in df.columns:
        if df[col_blood].dtype == "object":
            df[col_blood] = (
                df[col_blood]
                .astype(str)
                .str.upper()
                .map(BLOOD_MAP)
            )

    # =========================
    # 4. PAKSA NUMERIK
    # =========================
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # =========================
    # 5. ISI NaN (MEDIAN)
    # =========================
    df = df.fillna(df.median(numeric_only=True))

    return df[FEATURE_COLUMNS]