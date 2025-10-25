from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# --- Paths: pastikan file model ada di folder models/ dan gambar ada di static/hasil_plot/ ---
MODEL_PATH = "models/model_B_pruned.joblib"
MODEL_EXISTS = os.path.exists(MODEL_PATH)
if not MODEL_EXISTS:
    raise FileNotFoundError(f"Model tidak ditemukan di {MODEL_PATH}. Pastikan kamu menjalankan analysis_train.py dan menyimpan model.")

model = joblib.load(MODEL_PATH)

# --- Fitur sesuai urutan dataset (pastikan urutannya sama dengan yang dipakai saat training) ---
FEATURES = [
    'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke', 'HeartDiseaseorAttack',
    'PhysActivity', 'Fruits', 'Veggies', 'HvyAlcoholConsump', 'AnyHealthcare',
    'NoDocbcCost', 'GenHlth', 'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age',
    'Education', 'Income'
]

# --- Contoh autofill (bisa kamu edit) ---
EXAMPLES = {
    "Contoh: Tidak Diabetes": [0,0,1,22,0,0,0,1,1,1,0,1,0,2,3,2,0,1,25,4,5],
    "Contoh: Berisiko Diabetes": [1,1,1,34,1,0,1,0,0,0,0,1,1,4,12,10,1,1,55,2,2]
}

# --- Images untuk evaluasi (letakkan file di static/hasil_plot/) ---
EVAL_IMAGES = {
    "Confusion Matrix": "hasil_plot/B_confusion_matrix.png",
    "Feature Importance": "hasil_plot/feature_importance.png",
    "Decision Tree": "hasil_plot/tree_modelB.png",
    "ROC Curve": "hasil_plot/roc_curve_A_B.png"
}

@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = None
    probability = None
    autofill_data = None
    selected_example = None
    error = None

    # Jika memilih autofill contoh
    if request.method == "POST" and "example_select" in request.form and request.form.get("example_select") != "":
        selected_example = request.form.get("example_select")
        if selected_example in EXAMPLES:
            autofill_data = dict(zip(FEATURES, EXAMPLES[selected_example]))

    # Jika mengirim form prediksi
    elif request.method == "POST" and "predict_btn" in request.form:
        try:
            # Ambil input user sesuai FEATURES
            values = []
            for f in FEATURES:
                val = request.form.get(f)
                if val is None or val.strip() == "":
                    # default 0 jika kosong
                    val = 0
                # ubah ke float/int jika bisa
                try:
                    num = float(val)
                except:
                    num = 0.0
                values.append(num)

            X = pd.DataFrame([values], columns=FEATURES)
            pred = int(model.predict(X)[0])
            proba = model.predict_proba(X)[0][1]  # probabilitas kelas 1
            probability = round(proba * 100, 2)

            # Interpretasi manusiawi
            if pred == 0:
                prediction_text = "Model memprediksi: Tidak memiliki risiko diabetes saat ini."
                advice = "Tetap jaga pola makan & rutin cek kesehatan."
            else:
                prediction_text = "Model memprediksi: Berisiko mengalami diabetes."
                advice = "Sebaiknya konsultasi ke tenaga kesehatan & cek gula darah."

            # return result
            return render_template(
                "index.html",
                features=FEATURES,
                prediction_text=prediction_text,
                probability=probability,
                advice=advice,
                examples=EXAMPLES,
                autofill_data=dict(zip(FEATURES, values)),
                eval_images=EVAL_IMAGES
            )

        except Exception as e:
            error = f"Terjadi kesalahan saat prediksi: {e}"

    # Default GET
    return render_template(
        "index.html",
        features=FEATURES,
        prediction_text=prediction_text,
        probability=probability,
        advice=None,
        examples=EXAMPLES,
        autofill_data=autofill_data,
        selected_example=selected_example,
        error=error,
        eval_images=EVAL_IMAGES
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
