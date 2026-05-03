import numpy as np
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

# Generate sample data
np.random.seed(0)
X = 2 * np.random.rand(50, 1)
y = 3 + 4 * X + np.random.randn(50, 1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# =========================
# ✅ Normal Equation Method
# =========================
model_normal = LinearRegression()
model_normal.fit(X_train, y_train)

pred_normal = model_normal.predict(X_test)

rmse_normal = np.sqrt(mean_squared_error(y_test, pred_normal))
mae_normal = mean_absolute_error(y_test, pred_normal)

print("Normal Equation Results:\n")
print("RMSE:", rmse_normal)
print("MAE:", mae_normal)

# =========================
# ✅ Gradient Descent Method
# =========================
model_sgd = SGDRegressor(
    max_iter=1000,
    eta0=0.01,
    learning_rate='constant',
    random_state=0
)

# SGD needs 1D target
model_sgd.fit(X_train, y_train.ravel())

pred_sgd = model_sgd.predict(X_test)

rmse_sgd = np.sqrt(mean_squared_error(y_test, pred_sgd))
mae_sgd = mean_absolute_error(y_test, pred_sgd)

print("\nGradient Descent Results:\n")
print("RMSE:", rmse_sgd)
print("MAE:", mae_sgd)