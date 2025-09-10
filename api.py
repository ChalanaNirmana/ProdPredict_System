

from flask import Blueprint, request, jsonify

import numpy as np
import pickle as pkl
import os

api = Blueprint('api', __name__)



model_path = os.path.join("model", "best_svm.pkl")
scaler_path = os.path.join("model", "scaler.pkl")

with open(model_path, "rb") as f:
    model = pkl.load(f)

with open(scaler_path, "rb") as f:
    scaler = pkl.load(f)

@api.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        features = np.array([[data["coffee"], data["meetings"], data["bugs"],
                              data["loc"], data["sleep"], data["browsing"]]])
        scaled = scaler.transform(features)
        prediction = model.predict(scaled)[0]

        return jsonify(int(prediction))  # ✅ Only return 1 or 0

    except Exception as e:
        return jsonify({"error": str(e)}), 500
