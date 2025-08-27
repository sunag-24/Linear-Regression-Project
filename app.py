import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(page_title="Study Hours vs. Marks: Linear Regression", layout="wide")

# --- Load data ---
@st.cache_data
def load_data():
    df = pd.read_csv("Studyhours.csv")
    return df

data = load_data()

st.title("📈 Linear Regression Mini Project: Predicting Student Marks")
st.markdown(
    """
    This project demonstrates **Linear Regression with Gradient Descent** to predict student marks based on hours studied.
    """)

# --- Dataset Section ---
st.header("1. Dataset Overview")
st.dataframe(data, use_container_width=True)
col1, col2 = st.columns(2)
with col1:
    st.subheader("Basic Statistics")
    st.write(data.describe())

# --- Scatter Plot ---
with col2:
    st.subheader("Scatter Plot")
    fig1, ax1 = plt.subplots(figsize=(5, 4))
    ax1.scatter(data['StudyHours'], data['Marks'], color='royalblue', alpha=0.7)
    ax1.set_xlabel("Study Hours")
    ax1.set_ylabel("Marks")
    ax1.set_title("Study Hours vs. Marks")
    st.pyplot(fig1)

# --- Histograms ---
st.subheader("Histograms")
col3, col4 = st.columns(2)
with col3:
    fig2, ax2 = plt.subplots()
    sns.histplot(data['StudyHours'], kde=True, ax=ax2, color='deepskyblue')
    ax2.set_title("Distribution: Study Hours")
    st.pyplot(fig2)

with col4:
    fig3, ax3 = plt.subplots()
    sns.histplot(data['Marks'], kde=True, ax=ax3, color='green')
    ax3.set_title("Distribution: Marks")
    st.pyplot(fig3)

# --- Pre-process Data ---
X = data[['StudyHours']].values
y = data['Marks'].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_b = np.c_[np.ones((len(X_scaled), 1)), X_scaled]

# --- Linear Regression with Gradient Descent ---
st.header("2. Linear Regression with Gradient Descent")

with st.expander("Show Algorithm Explanation"):
    st.markdown("""
    * The data is standardized (zero mean, unit variance) for stable gradient descent.
    * Bias term is added.
    * Weights (intercept, slope) are updated iteratively to minimize Mean Squared Error (MSE).
    * **Animated training**: See how the regression line changes with each learning step!
    """)

n_epochs = 50
eta = 0.1
theta = np.random.randn(2)
history_theta, history_loss = [], []

for epoch in range(n_epochs):
    y_pred = X_b @ theta
    loss = np.mean((y_pred - y) ** 2)
    grads = 2 / len(X_b) * X_b.T @ (y_pred - y)
    theta -= eta * grads
    history_theta.append(theta.copy())
    history_loss.append(loss)

final_theta = history_theta[-1]

# --- Animation: Fitted Line over Training ---
st.subheader("Model Training Animation")
frames_to_show = st.slider(
    "Select epoch to preview fit (slide to animate):",
    min_value=1, max_value=n_epochs, value=1)

b, m = history_theta[frames_to_show-1]
x_vals = np.linspace(X_scaled.min(), X_scaled.max(), 100)
y_vals = b + m * x_vals
x_orig = scaler.inverse_transform(x_vals.reshape(-1, 1)).flatten()

fig4, (ax_data, ax_loss) = plt.subplots(1, 2, figsize=(11, 4.5))

# Plot (left): Current fit
ax_data.scatter(X, y, color='blue', alpha=0.7)
ax_data.plot(x_orig, y_vals, color='crimson', linewidth=2)
ax_data.set_xlabel('Study Hours')
ax_data.set_ylabel('Marks')
ax_data.set_title(f'Fit at Epoch {frames_to_show}/{n_epochs}')
ax_data.grid(True)

# Plot (right): Loss curve so far
xs = np.arange(frames_to_show)
ys = history_loss[:frames_to_show]
ax_loss.plot(xs, ys, color='green')
ax_loss.set_xlabel('Epoch')
ax_loss.set_ylabel('MSE Loss')
ax_loss.set_title(f'Loss = {history_loss[frames_to_show-1]:.2f}')
ax_loss.grid(True)

st.pyplot(fig4)
st.info("The red line shows the linear model at this epoch. Loss curve on the right shows error decreasing as model improves.")

# --- Learning Curves ---
st.subheader("Loss Over Training (Epochs)")
fig8, ax8 = plt.subplots()
ax8.plot(np.arange(n_epochs), history_loss, '-or')
ax8.set_xlabel("Epoch")
ax8.set_ylabel("MSE Loss")
ax8.set_title("Learning Curve: Loss vs Epoch")
st.pyplot(fig8)

# --- Final Model Visualizations ---
# Final model predictions (original scale X)
y_pred_final = X_b @ final_theta

st.header("3. Model Results & Evaluation")

col5, col6 = st.columns(2)
with col5:
    st.subheader("Fitted Line vs. Data (Final Epoch)")
    fig5, ax5 = plt.subplots()
    ax5.scatter(X, y, color='blue', alpha=0.65, label="Students")
    x_fit = np.linspace(X_scaled.min(), X_scaled.max(), 100)
    y_fit = final_theta[0] + final_theta[1] * x_fit
    ax5.plot(scaler.inverse_transform(x_fit.reshape(-1, 1)).flatten(), y_fit, color='crimson', label="Fitted Line", lw=2)
    ax5.set_xlabel("Study Hours")
    ax5.set_ylabel("Marks")
    ax5.set_title("Final Linear Fit")
    ax5.legend()
    st.pyplot(fig5)

with col6:
    st.subheader("Predicted vs. Actual")
    fig6, ax6 = plt.subplots()
    ax6.scatter(y, y_pred_final, color='darkorange', alpha=0.8, edgecolor='k')
    ax6.plot([y.min(), y.max()], [y.min(), y.max()], '--k', lw=2)
    ax6.set_xlabel("Actual Marks")
    ax6.set_ylabel("Predicted Marks")
    ax6.set_title("Predicted vs. Actual")
    st.pyplot(fig6)

# --- Residuals Plot ---
st.subheader("Residuals Plot (Errors)")
residuals = y - y_pred_final
fig7, ax7 = plt.subplots()
ax7.scatter(X, residuals, alpha=0.7)
ax7.hlines(0, X.min(), X.max(), colors='red', linestyles='dashed')
ax7.set_xlabel("Study Hours")
ax7.set_ylabel("Residual (Actual - Predicted)")
ax7.set_title("Residuals by Study Hours")
st.pyplot(fig7)

# --- Model Metrics ---
st.subheader("Model Metrics")
mse = mean_squared_error(y, y_pred_final)
r2 = r2_score(y, y_pred_final)
st.markdown(f"**Model equation (output space)**:  Marks ≈ {final_theta[0]:.2f} + {final_theta[1]:.2f} × Scaled(StudyHours)")
st.markdown(f"- Final Mean Squared Error (MSE): **{mse:.2f}**")
st.markdown(f"- R² Score: **{r2:.3f}**")

st.success("As study hours increase, predicted marks generally increase. The model demonstrates a strong, positive linear relationship.")

st.header("4. About This Project")
st.markdown("""
- This is a demo of linear regression and gradient descent using Python, Streamlit, pandas, sklearn, and matplotlib.
- Data: Study hours and student marks.
- Author: Sunag Aithal.
""")
