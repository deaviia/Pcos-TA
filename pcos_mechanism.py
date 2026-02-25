# pcos_mechanism.py
def tentukan_mekanisme_pcos(row):
    insulin = 0
    inflamasi = 0

    # INSULIN / METABOLIK
    if row["Have you gained weight recently?"] == 1:
        insulin += 1
    if row["Do you eat fast food regularly ?"] == 1:
        insulin += 1
    if row["Do you exercise on a regular basis ?"] == 0:
        insulin += 1
    if row["Are you noticing skin darkening recently?"] == 1:
        insulin += 1

    # INFLAMASI
    if row["Do you have pimples/acne on your face/jawline ?"] == 1:
        inflamasi += 1
    if row["Do you experience mood swings ?"] == 1:
        inflamasi += 1
    if row["Are you noticing skin darkening recently?"] == 1:
        inflamasi += 1

    if insulin >= 2 and inflamasi >= 2:
        return "Campuran"
    elif insulin >= 2:
        return "Resistensi Insulin"
    elif inflamasi >= 2:
        return "Inflamasi"
    else:
        return "Tidak Spesifik"
