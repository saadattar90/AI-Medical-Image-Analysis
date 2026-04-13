from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("models/predictive_model.pkl")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    features = np.array([[data["temperature"], data["process_temp"], data["speed"], data["torque"], data["wear"]]])
    
    prediction = model.predict(features)

    result = "Machine Failure Predicted!" if prediction[0] == 1 else "Machine Running Normally"

    return jsonify({"Prediction": result})

if __name__ == '__main__':
    app.run(debug=True)