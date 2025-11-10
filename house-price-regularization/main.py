import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# --- 1. Încarcă datele ---
data = fetch_california_housing(as_frame=True)
df = data.frame

# --- 2. Setează X și y ---
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# --- 3. Împărțire train/test ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 4. Scalează datele ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 5. Modele ---
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.1)
}

results = {}

# --- 6. Antrenează și evaluează ---
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results[name] = {"RMSE": rmse, "R2": r2}
    print(f"{name} -> RMSE: {rmse:.3f}, R2: {r2:.3f}")

# --- 7. Vizualizează comparația ---
plt.bar(results.keys(), [v["R2"] for v in results.values()])
plt.title("Compararea performanței modelelor")
plt.ylabel("R² Score")
plt.show()
