from flask import Flask, render_template, request, redirect, url_for
import joblib
import pandas as pd
import subprocess
import os  # ✅ Required for relative paths

app = Flask(__name__)

# -------------------------------
# BASE DIRECTORY (for exe)
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -------------------------------
# Load ML model & encoders
# -------------------------------
model = joblib.load(os.path.join(BASE_DIR, "shini_model.pkl"))
material_encoder = joblib.load(os.path.join(BASE_DIR, "material_encoder.pkl"))
model_encoder = joblib.load(os.path.join(BASE_DIR, "model_encoder.pkl"))

# -------------------------------
# Path to Excel data
# -------------------------------
DATA_FILE = os.path.join(BASE_DIR, "Train_Data.xlsx")


# -------------------------------
# INDEX PAGE (PREDICTION)
# -------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        user_input = {
            "material_type": request.form["material_type"],
            "bulk_density_min": float(request.form["bulk_density_min"]),
            "bulk_density_max": float(request.form["bulk_density_max"]),
            "drying_temp_min_c": float(request.form["drying_temp_min_c"]),
            "drying_temp_max_c": float(request.form["drying_temp_max_c"]),
            "std_drying_time_hr": float(request.form["std_drying_time_hr"]),
            "suitable_hourly_consumption_min": float(request.form["hourly_min"]),
            "suitable_hourly_consumption_max": float(request.form["hourly_max"]),
            "hygroscopic": request.form["hygroscopic"] == "true"
        }

        df_input = pd.DataFrame([user_input])
        df_input["material_type"] = material_encoder.transform(
            df_input["material_type"]
        )

        result = model.predict(df_input)
        prediction = model_encoder.inverse_transform(result)[0]

    return render_template("index.html", prediction=prediction)


# -------------------------------
# TRAIN MODEL ROUTE
# -------------------------------
@app.route("/train", methods=["POST"])
def train_model():
    # Run train.py without blocking
    subprocess.Popen(["python", os.path.join(BASE_DIR, "Train.py")])
    return "Model training started successfully!"


# -------------------------------
# DATA PAGE (VIEW + FILTER + ADD PRODUCT)
# -------------------------------
@app.route("/data", methods=["GET", "POST"])
def view_data():
    # Load Excel
    df = pd.read_excel(DATA_FILE, sheet_name='Data')

    # -------------------------------
    # ADD NEW RECORD
    # -------------------------------
    if request.method == "POST":
        new_row = {
            "product_series": request.form.get("product_series", ""),
            "model_name": request.form.get("model_name", ""),
            "material_type": request.form.get("material_type", ""),
            "max_drying_capacity_kg_hr": request.form.get("max_drying_capacity_kg_hr", ""),
            "min_drying_capacity_kg_hr": request.form.get("min_drying_capacity_kg_hr", ""),
            "hopper_capacity_kg": request.form.get("hopper_capacity_kg", ""),
            "hopper_volume_ltr": request.form.get("hopper_volume_ltr", ""),
            "bulk_density_min": request.form.get("bulk_density_min", ""),
            "bulk_density_max": request.form.get("bulk_density_max", ""),
            "drying_temp_min_c": request.form.get("drying_temp_min_c", ""),
            "drying_temp_max_c": request.form.get("drying_temp_max_c", ""),
            "std_drying_time_hr": request.form.get("std_drying_time_hr", ""),
            "airflow_m3_hr": request.form.get("airflow_m3_hr", ""),
            "heater_power_kw": request.form.get("heater_power_kw", ""),
            "suitable_hourly_consumption_min": request.form.get("suitable_hourly_consumption_min", ""),
            "suitable_hourly_consumption_max": request.form.get("suitable_hourly_consumption_max", ""),
            "moisture_removal_rate": request.form.get("moisture_removal_rate", ""),
            "hygroscopic": request.form.get("hygroscopic", ""),
            "application_notes": request.form.get("application_notes", ""),
            "recommended_model": request.form.get("recommended_model", "")
        }

        # Append new row and save
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_excel(DATA_FILE, index=False, sheet_name='Data')

        # Redirect to GET to prevent form resubmission
        return redirect(url_for('view_data'))

    # -------------------------------
    # FILTER DATA
    # -------------------------------
    material = request.args.get("material_type")
    model_name = request.args.get("model_name")

    if material:
        df = df[df["material_type"] == material]

    if model_name:
        df = df[df["model_name"] == model_name]

    materials = sorted(df["material_type"].dropna().unique())
    models = sorted(df["model_name"].dropna().unique())

    return render_template(
        "data.html",
        tables=df.to_dict(orient="records"),
        materials=materials,
        models=models
    )


# -------------------------------
# RUN APP
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
