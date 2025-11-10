🏠 House Price Prediction – Comparing Linear, Ridge, and Lasso Regression

This Python project demonstrates how to choose the right model and how regularization helps prevent overfitting, by comparing three different regression algorithms on real-world housing data from California:

🔹 Linear Regression

🔸 Ridge Regression (L2 regularization)

🟢 Lasso Regression (L1 regularization)
The project includes an interactive Streamlit app that allows you to adjust model parameters in real time and instantly visualize the effects on model performance.

📚 Overview

The goal of this project is to compare several regression approaches for a classic Machine Learning task – predicting house prices. By tuning the regularization parameters (alpha) for Ridge and Lasso, you can observe how model complexity affects:

Prediction error (RMSE)

Generalization ability (R² score)

Model coefficients (shrinkage and sparsity effects)

⚙️ Technologies Used

Python 3.10+

scikit-learn

Streamlit

pandas

numpy

matplotlib

seaborn

📦 Installation & Setup

Clone this repository:
git clone https://github.com/username/house-price-regularization.git

cd house-price-regularization

Create and activate a virtual environment (optional but recommended):
python -m venv venv
source venv/bin/activate # on Linux/Mac
venv\Scripts\activate # on Windows

Install dependencies:
pip install -r requirements.txt

Run the main training script:
python main.py

🚀 Running the Streamlit App

Launch the interactive dashboard:
streamlit run app/app.py

The app will open in your browser at:
http://localhost:8501

Use the sidebar controls to adjust:

α (alpha) for Ridge and Lasso regularization

Test size (train/test split ratio)

Random state (for reproducibility)

The app will display:

📊 A performance comparison table (RMSE and R²)

📈 Bar charts showing model scores

📉 Scatter plot comparing predicted vs actual values

🏆 The best-performing model based on R² score

📊 Example Results
Model	RMSE	R²
Linear Regression	0.73	0.61
Ridge Regression	0.72	0.62
Lasso Regression	0.75	0.59

📈 The visualizations generated in the app clearly show how regularization affects model performance and coefficient stability.

🧠 Theoretical Concept
1️⃣ Choosing the Right Model

Model selection depends on data complexity and the task objective. Simple models (like linear regression) might underfit, while complex ones might overfit. The goal is to find the right bias–variance tradeoff.

2️⃣ Regularization

Regularization reduces overfitting by penalizing large coefficients:

L1 (Lasso): pushes some coefficients exactly to zero, performing feature selection.

L2 (Ridge): shrinks all coefficients proportionally.

Elastic Net: combines both (not implemented here, but easy to extend).

3️⃣ Performance Evaluation

We measure:

RMSE (Root Mean Squared Error) → lower is better

R² (Coefficient of Determination) → higher is better
Cross-validation or test splits are used to ensure reliable evaluation.

📈 Future Improvements

Add Elastic Net model for hybrid regularization

Include feature importance visualization

Extend the dataset or allow user-uploaded data

Deploy the Streamlit app online via Streamlit Cloud or Render