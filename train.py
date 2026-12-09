
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load dataset
df = pd.read_csv("Housing.csv")

print("Dataset loaded successfully!")
print(df.head())

# 2. Clean data
df = df.drop_duplicates()
df = df.dropna()

# 3. Separate features and target
X = df.drop("price", axis=1)
y = df["price"]

# 4. Convert categorical columns
X = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)

# Save feature names for app.py
feature_names = X.columns.tolist()

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 6. Train model
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel training completed!")

# 7. Make predictions
y_pred = model.predict(X_test)

# 8. Evaluate model
print("\nModel Evaluation")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# 9. Save model and feature names
joblib.dump(model, "house_price_model.pkl")
joblib.dump(feature_names, "feature_names.pkl")

print("\nModel saved successfully!")
