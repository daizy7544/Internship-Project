import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import numpy as np

# Load dataset
df = pd.read_csv("House Price Prediction\\data.csv")

# Features and target
X = df[["Area_sqft", "Bedrooms", "Bathrooms"]]
y = df["Price_INR"]

# Train-test split (small test set just for evaluation)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate quickly
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Model trained.")
print(f"RMSE: {rmse:,.2f}")
print(f"R^2: {r2:.4f}")

# Coefficients
intercept = model.intercept_
coeffs = model.coef_
print("\nLinear regression formula (Price_INR):")
print(f"Price_INR = {intercept:.2f} + ({coeffs[0]:.2f} * Area_sqft) + ({coeffs[1]:.2f} * Bedrooms) + ({coeffs[2]:.2f} * Bathrooms)")

# Save model
joblib.dump(model, "model.joblib")
print("\nModel saved to model.joblib")
