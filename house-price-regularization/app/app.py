import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

st.set_page_config(page_title="🏠 House Price Prediction - Model Comparison", layout="wide")

# --- Title ---
st.title("🏠 Predicția prețului locuințelor - Compararea modelelor ML")
st.markdown("""
Această aplicație compară **Regresia Liniară**, **Ridge** și **Lasso** pentru predicția prețului locuințelor,
folosind dataset-ul California Housing. Poți ajusta parametrii și observa în timp real cum se schimbă performanțele.
""")

# --- Sidebar: Controls ---
st.sidebar.header("⚙️ Setări model")

ridge_alpha = st.sidebar.slider("Ridge α (regularizare L2)", 0.0, 10.0, 1.0, 0.1)
lasso_alpha = st.sidebar.slider("Lasso α (regularizare L1)", 0.0, 1.0, 0.1, 0.01)
test_size = st.sidebar.slider("Proporția setului de test", 0.1, 0.5, 0.2, 0.05)
random_state = st.sidebar.number_input("Random State", 0, 100, 42)

# --- Load data ---
data = fetch_california_housing(as_frame=True)
df = data.frame

# --- Split ---
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state
)

# --- Scale ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Models ---
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=ridge_alpha),
    "Lasso Regression": Lasso(alpha=lasso_alpha)
}

results = {}
predictions = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results[name] = {"RMSE": rmse, "R²": r2}
    predictions[name] = y_pred

# --- Display results ---
st.subheader("📈 Performanță modele")
results_df = pd.DataFrame(results).T.round(3)
st.dataframe(results_df, use_container_width=True)

# --- Bar chart ---
st.subheader("📊 Comparație vizuală")
col1, col2 = st.columns(2)

with col1:
    fig1, ax1 = plt.subplots()
    ax1.bar(results_df.index, results_df["R²"], color=["#3498db", "#e67e22", "#2ecc71"])
    ax1.set_title("R² Score (valoare mai mare = mai bine)")
    st.pyplot(fig1)

with col2:
    fig2, ax2 = plt.subplots()
    ax2.bar(results_df.index, results_df["RMSE"], color=["#3498db", "#e67e22", "#2ecc71"])
    ax2.set_title("RMSE (valoare mai mică = mai bine)")
    st.pyplot(fig2)

# --- Scatter comparison ---
st.subheader("📉 Predicții vs valori reale")
fig3, ax3 = plt.subplots()
ax3.scatter(y_test, predictions["Linear Regression"], alpha=0.5, label="Linear")
ax3.scatter(y_test, predictions["Ridge Regression"], alpha=0.5, label="Ridge")
ax3.scatter(y_test, predictions["Lasso Regression"], alpha=0.5, label="Lasso")
ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "k--", lw=2)
ax3.set_xlabel("Valori reale")
ax3.set_ylabel("Predicții")
ax3.legend()
st.pyplot(fig3)

# --- Summary ---
best_model = max(results.items(), key=lambda x: x[1]["R²"])
st.success(f"🏆 Cel mai bun model este **{best_model[0]}** cu R² = {best_model[1]['R²']:.3f}")
