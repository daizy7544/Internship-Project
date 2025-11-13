from flask import Flask, request, render_template
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model
model = joblib.load("model.joblib")

def format_inr(x):
    val = int(round(float(x)))
    return "₹ " + f"{val:,}"

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", prediction=None)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        area = float(request.form.get("area", 0))
        bedrooms = int(request.form.get("bedrooms", 0))
        bathrooms = int(request.form.get("bathrooms", 0))
    except ValueError:
        return render_template("index.html", prediction="Please enter valid numeric values.")

    # Use a DataFrame to match training column names
    input_df = pd.DataFrame([[area, bedrooms, bathrooms]],
                            columns=["Area_sqft", "Bedrooms", "Bathrooms"])

    try:
        pred = model.predict(input_df)[0]
        if pred < 100000:
            pred = 100000
        formatted = format_inr(pred)
        return render_template("index.html", prediction=f"Predicted House Price: {formatted}")
    except Exception as e:
        return render_template("index.html", prediction=f"Error during prediction: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
