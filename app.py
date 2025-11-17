from flask import Flask, request, render_template, flash
import pandas as pd
import joblib
import os

# FIX untuk Vercel
os.environ["MPLCONFIGDIR"] = "/tmp"

app = Flask(__name__)
app.secret_key = "secret123"

# ==========================
# LOAD MODEL & PREPROCESSOR
# ==========================
model = joblib.load("models/ridge_best_compressed.sav")
scaler = joblib.load("models/scaler_compressed.sav")
columns = joblib.load("models/columns_compressed.pkl")


# ==========================
# MAIN ROUTE
# ==========================
@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":

        model_mobil = request.form.get("model")
        transmission = request.form.get("transmission")
        fuelType = request.form.get("fuelType")
        year = request.form.get("year")
        mileage = request.form.get("mileage")
        tax = request.form.get("tax")
        mpg = request.form.get("mpg")
        engineSize = request.form.get("engineSize")

        if not all([model_mobil, transmission, fuelType, year, mileage, tax, mpg, engineSize]):
            flash("⚠️ Mohon lengkapi semua field sebelum submit.", "error")
            return render_template("index.html", result=None)

        try:
            year = int(year)
            mileage = float(mileage)
            tax = float(tax)
            mpg = float(mpg)
            engineSize = float(engineSize)
        except:
            flash("⚠️ Pastikan format angka sudah benar.", "error")
            return render_template("index.html", result=None)

        df = pd.DataFrame([{
            "model": model_mobil,
            "transmission": transmission,
            "fuelType": fuelType,
            "year": year,
            "mileage": mileage,
            "tax": tax,
            "mpg": mpg,
            "engineSize": engineSize
        }])

        df = pd.get_dummies(df)
        df = df.reindex(columns=columns, fill_value=0)

        df_scaled = scaler.transform(df)

        pred_euro = model.predict(df_scaled)[0]
        pred_rupiah = pred_euro * 17400

        result = {
            "euro": f"€ {pred_euro:,.2f}",
            "rupiah": f"Rp {pred_rupiah:,.0f}"
        }

        return render_template("index.html", result=result)

    return render_template("index.html", result=None)


# WAJIB UNTUK VERCEL
app = app
