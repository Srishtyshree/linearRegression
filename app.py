import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

# ==========================================
# Data Generation
# ==========================================
def generate_data(dataset_type, noise=1.0, outliers=False):
    np.random.seed(42)  # For reproducibility
    X = np.linspace(-5, 5, 50)
    true_m = 2.0
    true_b = 1.0
    y = true_m * X + true_b
    
    if dataset_type == "Clean":
        noise_level = 0.5
    elif dataset_type == "Noisy":
        noise_level = 4.0
    elif dataset_type == "Custom":
        noise_level = noise
    else:
        noise_level = 1.0
        
    y += np.random.normal(0, noise_level, len(X))
    
    if outliers:
        outlier_indices = np.random.choice(len(X), 5, replace=False)
        y[outlier_indices] += np.random.normal(30, 10, 5) * np.random.choice([1, -1], 5)
        
    return X, y, true_m, true_b

# ==========================================
# Helper Functions
# ==========================================
def compute_mse(X, y, m, b):
    y_pred = m * X + b
    return np.mean((y - y_pred)**2)

def generate_loss_surface(X, y):
    m_vals = np.linspace(-3, 7, 40)
    b_vals = np.linspace(-4, 6, 40)
    M, B = np.meshgrid(m_vals, b_vals)
    Z = np.zeros_like(M)
    for i in range(len(m_vals)):
        for j in range(len(b_vals)):
            Z[j, i] = compute_mse(X, y, M[j, i], B[j, i])
    return M, B, Z, m_vals, b_vals

def run_gradient_descent(X, y, start_m, start_b, lr, iterations):
    m, b = start_m, start_b
    history = [(m, b, compute_mse(X, y, m, b))]
    for _ in range(iterations):
        y_pred = m * X + b
        dm = -2 * np.mean(X * (y - y_pred))
        db = -2 * np.mean(y - y_pred)
        m -= lr * dm
        b -= lr * db
        history.append((m, b, compute_mse(X, y, m, b)))
    return history

# ==========================================
# App UI Layout & Logic
# ==========================================
st.set_page_config(page_title="Interactive Linear Regression", layout="wide")

st.title("📈 Interactive Linear Regression Visualizer")
st.markdown("Explore how Linear Regression learns, fits data, and minimizes error using Gradient Descent.")

# ----- Sidebar Controls -----
st.sidebar.header("1. Dataset Config")
dataset_type = st.sidebar.selectbox("Dataset Type", ["Clean", "Noisy", "Custom"])
noise_level = st.sidebar.slider("Custom Noise Level", 0.0, 10.0, 1.0, step=0.5, disabled=(dataset_type != "Custom"))
outliers = st.sidebar.toggle("Inject Outliers", False)

# Generate current data
X, y, true_m, true_b = generate_data(dataset_type, noise=noise_level, outliers=outliers)

st.sidebar.header("2. Manual Model Parameters")
m_slider = st.sidebar.slider("Slope (m)", -5.0, 10.0, 0.0, 0.1)
b_slider = st.sidebar.slider("Intercept (b)", -10.0, 10.0, 0.0, 0.1)

st.sidebar.header("3. Gradient Descent Params")
lr = st.sidebar.slider("Learning Rate (\u03b1)", 0.001, 0.1, 0.01, 0.001, format="%.3f")
iterations = st.sidebar.slider("Iterations", 10, 200, 50, step=10)

# ----- Main Tabs -----
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Data & Line Fit",
    "2. Error (MSE)",
    "3. Loss Landscape",
    "4. Gradient Descent",
    "5. Learning Rate",
    "6. Noise & Robustness"
])

current_y_pred = m_slider * X + b_slider
current_mse = compute_mse(X, y, m_slider, b_slider)

st.sidebar.markdown("---")
st.sidebar.header("📊 Real-time Error")
st.sidebar.metric(label="Current Mean Squared Error (MSE)", value=f"{current_mse:.4f}")

with tab1:
    st.header("Data Distribution & Line Fitting")
    st.markdown("**Concept**: Linear Regression assumes a linear relationship $y = mx + b$. Move the sliders in the sidebar to manually fit the red line to the blue data points.")
    
    st.info(f"**Live Error (MSE)**: {current_mse:.4f}")
    
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Data Points', marker=dict(color='blue', size=8, opacity=0.7)))
    fig1.add_trace(go.Scatter(x=X, y=current_y_pred, mode='lines', name=f'Hypothesis (m={m_slider}, b={b_slider})', line=dict(color='red', width=3)))
    fig1.update_layout(xaxis_title="X", yaxis_title="y", margin=dict(t=20))
    st.plotly_chart(fig1, use_container_width=True)

with tab2:
    st.header("Error / Loss Function (MSE)")
    st.markdown("**Concept**: We measure the ‘goodness’ of the fit using **Mean Squared Error (MSE)**. It calculates the average of the squared residuals (differences between the predicted line and actual data).")
    
    st.metric(label="Current Mean Squared Error (MSE)", value=f"{current_mse:.4f}")
    
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Data Points', marker=dict(color='blue', opacity=0.7)))
    fig2.add_trace(go.Scatter(x=X, y=current_y_pred, mode='lines', name='Hypothesis Line', line=dict(color='red', width=2)))
    
    # Add vertical residual lines
    for i in range(len(X)):
        fig2.add_trace(go.Scatter(
            x=[X[i], X[i]], 
            y=[y[i], current_y_pred[i]], 
            mode='lines', 
            line=dict(color='orange', dash='dot', width=1.5), 
            showlegend=False,
            hoverinfo='skip'
        ))
    
    fig2.update_layout(xaxis_title="X", yaxis_title="y", margin=dict(t=20))
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.header("Loss Surface (Parameter Space)")
    st.markdown("**Concept**: The Loss Surface shows how the MSE changes across different values of $m$ and $b$. We want to find the parameter combination that yields the lowest loss (the global minimum).")
    
    M, B, Z, m_vals, b_vals = generate_loss_surface(X, y)
    
    view_type = st.radio("Select View:", ["3D Surface", "2D Contour"], horizontal=True)
    
    if view_type == "3D Surface":
        fig3 = go.Figure(data=[go.Surface(z=Z, x=m_vals, y=b_vals, colorscale='Viridis', opacity=0.8)])
        fig3.add_trace(go.Scatter3d(
            x=[m_slider], y=[b_slider], z=[current_mse], 
            mode='markers', marker=dict(color='red', size=8, symbol='circle'), 
            name='Current Manual Position'
        ))
        fig3.update_layout(scene=dict(xaxis_title='Slope (m)', yaxis_title='Intercept (b)', zaxis_title='MSE Loss'), margin=dict(t=20, b=20, l=20, r=20))
    else:
        fig3 = go.Figure(data=[go.Contour(z=Z, x=m_vals, y=b_vals, colorscale='Viridis')])
        fig3.add_trace(go.Scatter(
            x=[m_slider], y=[b_slider], 
            mode='markers', marker=dict(color='red', size=12, symbol='x'), 
            name='Current Manual Position'
        ))
        fig3.update_layout(xaxis_title='Slope (m)', yaxis_title='Intercept (b)', margin=dict(t=20))
        
    st.plotly_chart(fig3, use_container_width=True)

with tab4:
    st.header("Gradient Descent (Optimization Process)")
    st.markdown("**Concept**: Gradient Descent iteratively updates parameters by moving in the opposite direction of the gradient. This minimizes the MSE loss.")
    
    start_m = st.number_input("Starting m", value=0.0)
    start_b = st.number_input("Starting b", value=-5.0)
    
    if st.button("▶️ Run Gradient Descent", type="primary"):
        history = run_gradient_descent(X, y, start_m, start_b, lr, iterations)
        m_hist = [h[0] for h in history]
        b_hist = [h[1] for h in history]
        loss_hist = [h[2] for h in history]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Trajectory on Loss Contour")
            fig4 = go.Figure(data=[go.Contour(z=Z, x=m_vals, y=b_vals, colorscale='Viridis', contours_coloring='heatmap')])
            fig4.add_trace(go.Scatter(x=m_hist, y=b_hist, mode='lines+markers', line=dict(color='red', width=2), marker=dict(size=4), name='Optimization Path'))
            fig4.update_layout(xaxis_title='Slope (m)', yaxis_title='Intercept (b)')
            st.plotly_chart(fig4, use_container_width=True)
        
        with col2:
            st.subheader("Final Fit Comparison")
            final_m, final_b = m_hist[-1], b_hist[-1]
            fig4b = go.Figure()
            fig4b.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Data', marker=dict(color='blue')))
            fig4b.add_trace(go.Scatter(x=X, y=(start_m*X + start_b), mode='lines', name='Initial Line', line=dict(color='gray', dash='dash')))
            fig4b.add_trace(go.Scatter(x=X, y=(final_m*X + final_b), mode='lines', name='Final Optimized Line', line=dict(color='green', width=3)))
            fig4b.update_layout(xaxis_title='X', yaxis_title='y')
            st.plotly_chart(fig4b, use_container_width=True)

with tab5:
    st.header("Learning Rate & Convergence Behavior")
    st.markdown("**Concept**: The Learning Rate ($\\alpha$) determines the step size during optimization. A rate too small converges slowly, while one too large may diverge or oscillate.")
    
    lrs_to_test = [0.001, 0.01, 0.05, 0.12]
    fig5 = go.Figure()
    
    for test_lr in lrs_to_test:
        hist = run_gradient_descent(X, y, -5.0, -5.0, test_lr, 50)
        loss_history = [h[2] for h in hist]
        
        fig5.add_trace(go.Scatter(
            y=loss_history, 
            mode='lines+markers', 
            name=f'LR = {test_lr}', 
            marker=dict(size=4)
        ))
        
    fig5.update_layout(
        xaxis_title="Iteration", 
        yaxis_title="MSE Loss", 
        yaxis_type="log",
        title="MSE vs. Iteration for Various Learning Rates"
    )
    st.plotly_chart(fig5, use_container_width=True)

with tab6:
    st.header("Effect of Noise & Outliers")
    st.markdown("**Concept**: Linear Regression is highly sensitive to outliers because it minimizes the *squared* error. A single outlier can significantly skew the optimal line.")
    
    # Generate parallel datasets
    X_clean, y_clean, _, _ = generate_data("Clean", noise=0.5, outliers=False)
    X_outlier, y_outlier, _, _ = generate_data("Clean", noise=0.5, outliers=True)
    
    reg_clean = LinearRegression().fit(X_clean.reshape(-1, 1), y_clean)
    reg_outlier = LinearRegression().fit(X_outlier.reshape(-1, 1), y_outlier)
    
    st.markdown("We compare an optimal regression line fitted to **clean data** vs **data with anomalous outliers injected**.")
    
    fig6 = go.Figure()
    fig6.add_trace(go.Scatter(x=X_outlier, y=y_outlier, mode='markers', name='Dataset (With Outliers)', marker=dict(color='purple', size=8)))
    
    fig6.add_trace(go.Scatter(
        x=X_clean, y=reg_clean.predict(X_clean.reshape(-1, 1)), 
        mode='lines', name='Fit (Without Outliers)', 
        line=dict(color='green', width=3)
    ))
    
    fig6.add_trace(go.Scatter(
        x=X_outlier, y=reg_outlier.predict(X_outlier.reshape(-1, 1)), 
        mode='lines', name='Fit (With Outliers)', 
        line=dict(color='red', dash='dash', width=3)
    ))
    
    fig6.update_layout(xaxis_title="X", yaxis_title="y", title="Impact of Outliers on Regression Fit")
    st.plotly_chart(fig6, use_container_width=True)
