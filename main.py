import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm

# Original Data
x = np.array([2, 3, 5, 6, 7, 8, 9, 10, 11, 12])
y = np.array([45, 50, 60, 65, 70, 75, 78, 82, 88, 92])

x_bar, y_bar = np.mean(x), np.mean(y)
num   = np.sum((x - x_bar) * (y - y_bar))
den_x = np.sqrt(np.sum((x - x_bar)**2))
den_y = np.sqrt(np.sum((y - y_bar)**2))
r = num / (den_x * den_y)

byx = r * (den_y / den_x)
bxy = r * (den_x / den_y)
c_yx = y_bar - byx * x_bar
c_xy = x_bar - bxy * y_bar

# --- TASK 1: Replace final marks 92 with 40 ---
y_mod = np.array([45, 50, 60, 65, 70, 75, 78, 82, 88, 40])
r_mod, p_mod = stats.pearsonr(x, y_mod)
slope_mod, intercept_mod, _, _, _ = stats.linregress(x, y_mod)
y_fit_mod = slope_mod * x + intercept_mod
residuals_mod = y_mod - y_fit_mod

print("--- Task 1 ---")
print(f"Original r = {r:.6f} | Modified r = {r_mod:.6f} (p = {p_mod:.6f})")
print("Modified Residuals:", np.round(residuals_mod, 2))

# --- TASK 2: Predict marks at 4 and 15 hours ---
print("\n--- Task 2 ---")
for h in [4, 15]:
    pred = byx * h + c_yx
    kind = "Interpolation" if x.min() <= h <= x.max() else "Extrapolation"
    print(f"Predicted marks at {h} hours = {pred:.2f} ({kind})")

# --- TASK 3: Reverse Judge B's ranks ---
judge_A = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
judge_B = np.array([3, 4, 2, 1, 5, 8, 7, 6, 9, 10])
rho_orig, _ = stats.spearmanr(judge_A, judge_B)

judge_B_rev = judge_B[::-1]
rho_rev, _ = stats.spearmanr(judge_A, judge_B_rev)

print("\n--- Task 3 ---")
print(f"Original Spearman rho = {rho_orig:.6f}")
print(f"Reversed Spearman rho = {rho_rev:.6f}")

# --- TASK 4: Statsmodels OLS for Confidence Intervals ---
print("\n--- Task 4: Statsmodels OLS ---")
X_sm = sm.add_constant(x)  # Adds intercept column
ols_model = sm.OLS(y, X_sm).fit()
print(ols_model.summary())

ci = ols_model.conf_int(alpha=0.05)
print("\n95% Confidence Intervals:")
print(f"Intercept: [{ci[0, 0]:.4f}, {ci[0, 1]:.4f}]")
print(f"Slope:     [{ci[1, 0]:.4f}, {ci[1, 1]:.4f}]")

# --- Updated Plots ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Plot 1: Original vs Modified Regression
xf = np.linspace(x.min() - 0.5, x.max() + 0.5, 200)
axes[0].scatter(x, y, color='blue', s=70, label='Original Data')
axes[0].scatter(12, 40, color='orange', s=100, zorder=6, label='Outlier (12, 40)')
axes[0].plot(xf, byx * xf + c_yx, 'r-', lw=2, label=f'Orig Fit (r={r:.3f})')
axes[0].plot(xf, slope_mod * xf + intercept_mod, 'm--', lw=2, label=f'Mod Fit (r={r_mod:.3f})')
axes[0].set_title('Effect of Outlier on Regression')
axes[0].legend(fontsize=8)

# Plot 2: Residual Plot (Modified Data)
axes[1].scatter(y_fit_mod, residuals_mod, color='purple', s=60)
axes[1].axhline(0, color='red', linestyle='--', lw=2)
axes[1].set_xlabel('Fitted Values (Modified)')
axes[1].set_ylabel('Residuals')
axes[1].set_title('Residual Plot (With Outlier)')

# Plot 3: Reversed Spearman Rank Correlation
axes[2].scatter(judge_A, judge_B_rev, color='darkorange', s=70)
axes[2].plot([1, 10], [10, 1], 'r--', lw=2, label='Perfect Inverse Rank')
axes[2].set_title(f'Reversed Rank Plot (rho={rho_rev:.4f})')
axes[2].legend()

plt.tight_layout()
plt.show()