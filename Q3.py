import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Load dataset
data = load_iris()
# print(data.feature_names)
X = data.data
y = data.target

# Add noise (optional, as in your notebook)
np.random.seed(42)
noise = np.random.normal(0, 0.7, X.shape)
X = X + noise

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# ✅ KNN Classifier
# =========================
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

y_pred_knn = knn.predict(X_test)

knn_acc = accuracy_score(y_test, y_pred_knn)
knn_cm = confusion_matrix(y_test, y_pred_knn)

# =========================
# ✅ Logistic Regression
# =========================
lr = LogisticRegression(max_iter=200)
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

lr_acc = accuracy_score(y_test, y_pred_lr)
lr_cm = confusion_matrix(y_test, y_pred_lr)

# =========================
# Output
# =========================
print("KNN Results")
print("Accuracy:", round(knn_acc, 2))
print("Confusion Matrix:\n", knn_cm)

print("\nLogistic Regression Results")
print("Accuracy:", round(lr_acc, 2))
print("Confusion Matrix:\n", lr_cm)