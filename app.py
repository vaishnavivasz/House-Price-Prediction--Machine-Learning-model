from flask import Flask, request, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load model and preprocessor
try:
    model = joblib.load("house_model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    print("Model and preprocessor loaded successfully.")
except Exception as e:
    model = None
    preprocessor = None
    print(f"Error loading model: {e}")

@app.route('/')
def home():
    return "House Price Prediction API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or preprocessor is None:
        return jsonify({"error": "Model not loaded!"}), 500

    data = request.json  # Get JSON payload
    try:
        input_df = pd.DataFrame([data])
        input_processed = preprocessor.transform(input_df)
        prediction = model.predict(input_processed)[0]

        return jsonify({"predicted_price": round(prediction)})

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)
