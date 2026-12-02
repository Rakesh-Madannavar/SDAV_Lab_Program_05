import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Dataset
x = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=float)
y = np.array([28, 62, 87, 123, 148, 182, 208, 245, 268, 302], dtype=float)
X = x.reshape(-1, 1)

# Task 1: Pearson correlation coefficient
r_manual = np.sum((x - x.mean()) * (y - y.mean())) / np.sqrt(
    np.sum((x - x.mean()) ** 2) * np.sum((y - y.mean()) ** 2)
)
r_scipy, p_pearson = stats.pearsonr(x, y)

# Task 2: Spearman rank correlation coefficient
rho_scipy, p_spearman = stats.spearmanr(x, y)

print(f"Pearson r (manual): {r_manual:.6f} | (scipy): {r_scipy:.6f}, p = {p_pearson:.3e}")
print(f"Spearman rho (scipy): {rho_scipy:.6f}, p = {p_spearman:.3e}")

# Task 3: Relationship interpretation
print("\nInterpretation: Very strong positive linear correlation and perfect monotonic rank order.")

# Task 4 & 5: Train Simple Linear Regression model & get slope and intercept
model = LinearRegression()
model.fit(X, y)
slope = model.coef_[0]
intercept = model.intercept_

print(f"\nRegression Equation: y = {slope:.4f}x + ({intercept:.4f})")
print(f"Slope: {slope:.6f}, Intercept: {intercept:.6f}")

# Task 6: Predict driving range at 75% battery charge
charge_target = 75.0
pred_75 = model.predict([[charge_target]])[0]
print(f"\nPredicted driving range at {charge_target:.0f}% charge: {pred_75:.2f} km")

# Task 8: Evaluate model using MSE and R^2 score
y_pred = model.predict(X)
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)
print(f"\nMSE: {mse:.4f}")
print(f"R^2 Score: {r2:.6f}")

# Task 7: Visualize actual data and regression line
plt.figure(figsize=(8, 5))
plt.scatter(x, y, color="royalblue", s=70, label="Actual Data", zorder=4)

x_line = np.linspace(x.min(), x.max(), 200)
y_line = intercept + slope * x_line
plt.plot(x_line, y_line, color="crimson", lw=2, label=f"Regression Line (y = {slope:.4f}x {intercept:+.4f})")

plt.scatter([charge_target], [pred_75], color="darkorange", s=95, marker="D",
            label=f"75% Charge -> {pred_75:.2f} km", zorder=5)

plt.title("EV Driving Range vs. Battery Charge Percentage")
plt.xlabel("Battery Charge (%)")
plt.ylabel("Driving Range (km)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()