# feature_engineering.py

def buat_tipe_pcos(row):
    androgen = (
        row["Do you have excessive body/facial hair growth ?"] +
        row["Do you have pimples/acne on your face/jawline ?"] +
        row["Do have hair loss/hair thinning/baldness ?"]
    )

    metabolik = (
        row["Have you gained weight recently?"] +
        row["Do you eat fast food regularly ?"] +
        (1 - row["Do you exercise on a regular basis ?"])
    )

    menstruasi = 1 if row["Are your periods regular ?"] == 0 else 0

    if androgen >= 2 and metabolik >= 2:
        return "PCOS Campuran"
    elif androgen >= 2:
        return "PCOS Hiperandrogen"
    elif metabolik >= 2:
        return "PCOS Metabolik"
    elif menstruasi == 1:
        return "PCOS Ovulatorik"
    else:
        return "Normal"


def hitung_skor_keparahan(row):
    skor = 0

    skor += row["Do you have excessive body/facial hair growth ?"]
    skor += row["Do you have pimples/acne on your face/jawline ?"]
    skor += row["Do have hair loss/hair thinning/baldness ?"]
    skor += row["Have you gained weight recently?"]
    skor += row["Do you eat fast food regularly ?"]
    skor += (1 - row["Do you exercise on a regular basis ?"])
    skor += 1 if row["Are your periods regular ?"] == 0 else 0

    return skor * 10  # jadi persen
