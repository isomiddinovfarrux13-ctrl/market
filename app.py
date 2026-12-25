import joblib
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)
model, ustunlar = joblib.load("model.joblib")

SONLI = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
MATNLI = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
          "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
          "PaperlessBilling", "PaymentMethod"]

@app.get("/")
def home():
    return jsonify(holat="ishlayapti")

@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(xato="JSON obyekt yuboring"), 400

    yoq = [u for u in SONLI + MATNLI if u not in data]
    if yoq:
        return jsonify(xato="Maydonlar yetishmayapti", maydonlar=yoq), 400

    qator = pd.DataFrame([{u: data[u] for u in SONLI + MATNLI}])
    try:
        qator[SONLI] = qator[SONLI].astype(float)
    except (ValueError, TypeError):
        return jsonify(xato="Sonli maydonlarda son kerak"), 400

    X = pd.get_dummies(qator).reindex(columns=ustunlar, fill_value=0)
    ehtimol = float(model.predict_proba(X)[0][1])
    return jsonify(churn="keladi" if ehtimol >= 0.5 else "kelmaydi",
                   ehtimollik=round(ehtimol, 3))

