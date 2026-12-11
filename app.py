
from flask import Flask, render_template, request
import joblib
import pandas as pd
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "heart_disease_gwo.joblib"

# Memuat model dan preprocessing
bundle = joblib.load(MODEL_PATH)

preprocessor = bundle["preprocessor"]
model = bundle["model"]
feature_names = bundle["feature_names"]
target_names = bundle["target_names"]


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    interpretation = None
    error = None
    form_data = {}

    if request.method == "POST":
        try:
            form_data = request.form.to_dict()

            input_data = {
                feature: float(request.form[feature])
                for feature in feature_names
            }

            input_df = pd.DataFrame(
                [input_data],
                columns=feature_names
            )

            processed_data = preprocessor.transform(input_df)
            result = int(model.predict(processed_data)[0])

            prediction = target_names[result]

            # Interpretasi berdasarkan kelas prediksi
            if result == 0:
                interpretation = (
                    "Berdasarkan kombinasi parameter yang dimasukkan, "
                    "model Decision Tree + GWO mengklasifikasikan data "
                    "ke dalam kelas 0 (Tidak Terindikasi). "
                    "Artinya, pola data tersebut termasuk kategori "
                    "Tidak Terindikasi menurut model."
                )

            elif result == 1:
                interpretation = (
                    "Berdasarkan kombinasi parameter yang dimasukkan, "
                    "model Decision Tree + GWO mengklasifikasikan data "
                    "ke dalam kelas 1 (Terindikasi). "
                    "Artinya, pola data tersebut termasuk kategori "
                    "Terindikasi menurut model."
                )

            else:
                interpretation = (
                    "Model menghasilkan kelas klasifikasi "
                    "yang belum memiliki interpretasi khusus."
                )

        except (ValueError, KeyError) as e:
            error = f"Input tidak valid: {e}"

    return render_template(
        "index.html",
        feature_names=feature_names,
        prediction=prediction,
        interpretation=interpretation,
        error=error,
        form_data=form_data
    )


if __name__ == "__main__":
    app.run(debug=True)
