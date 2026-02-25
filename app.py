from flask import Flask, render_template, request
import pandas as pd
import joblib

from preprocessing import preprocess

app = Flask(__name__)

# =============================
# LOAD MODEL
# =============================
gbr = joblib.load("model/gbr_keparahan.pkl")

# =============================
# BERANDA
# =============================
@app.route("/")
def beranda():
    return render_template("beranda.html")

# =============================
# PREDIKSI (FORM + MODEL)
# =============================
@app.route("/prediksi", methods=["GET", "POST"])
def prediksi():
    result = None

    if request.method == "POST":
        # =============================
        # INPUT FORM (ASLI KAMU)
        # =============================
        riwayat_pcos = request.form["riwayat_pcos"]

        data = {
            "Age (in Years)": request.form["age"],
            "Weight (in Kg)": request.form["weight"],
            "Height (in Cm)": request.form["height"],
            "Can you tell us your blood group ?": request.form["blood"],
            "After how many months do you get your periods?": request.form["cycle"],
            "Have you gained weight recently?": request.form["weight_gain"],
            "Do you have excessive body/facial hair growth ?": request.form["hair"],
            "Are you noticing skin darkening recently?": request.form["dark"],
            "Do have hair loss/hair thinning/baldness ?": request.form["loss"],
            "Do you have pimples/acne on your face/jawline ?": request.form["acne"],
            "Do you eat fast food regularly ?": request.form["fastfood"],
            "Do you exercise on a regular basis ?": request.form["exercise"],
            "Do you experience mood swings ?": request.form["mood"],
            "Are your periods regular ?": request.form["period"],
            "How long does your period last ? (in Days)": request.form["days"]
        }

        # =============================
        # PREPROCESSING
        # =============================
        df = pd.DataFrame([data])
        df = preprocess(df)

        # =============================
        # MODEL PREDICTION (REGRESI)
        # =============================
        keparahan = round(gbr.predict(df)[0], 2)

        # =============================
        # INTERPRETASI KEPARAHAN
        # =============================
        if keparahan < 30:
            level = "Sangat Rendah"
            interpretasi = "Gejala PCOS minimal atau tidak signifikan."
        elif keparahan < 50:
            level = "Rendah"
            interpretasi = "Terdapat beberapa gejala PCOS ringan."
        elif keparahan < 70:
            level = "Sedang"
            interpretasi = "Gejala PCOS cukup dominan dan perlu perhatian."
        else:
            level = "Tinggi"
            interpretasi = "Gejala PCOS dominan dengan tingkat keparahan tinggi."

        # =============================
        # STATUS SKRINING
        # =============================
        if keparahan < 30:
            status = "Tidak Terindikasi PCOS"
        elif keparahan < 50:
            status = "Risiko PCOS Rendah"
        else:
            status = "Terindikasi PCOS"

        # =============================
        # KIRIM KE HTML
        # =============================
        result = {
            "status": status,
            "skor": keparahan,
            "level": level,
            "interpretasi": interpretasi
        }

    return render_template("prediksi.html", result=result)

# =============================
# SARAN
# =============================
@app.route("/saran")
def saran():
    return render_template("saran.html")


if __name__ == "__main__":
    app.run(debug=True)
