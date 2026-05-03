import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
X, y = load_iris(return_X_y=True)

# Add noise (optional)
np.random.seed(42)
X = X + np.random.normal(0, 0.3, X.shape)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# =========================
# ✅ Gini Index Model
# =========================
gini = DecisionTreeClassifier(criterion='gini', max_depth=3)
gini.fit(X_train, y_train)

# =========================
# ✅ Entropy Model
# =========================
entropy = DecisionTreeClassifier(criterion='entropy', max_depth=3)
entropy.fit(X_train, y_train)

# Predictions
gini_pred = gini.predict(X_test)
entropy_pred = entropy.predict(X_test)

# Accuracy
gini_acc = accuracy_score(y_test, gini_pred)
entropy_acc = accuracy_score(y_test, entropy_pred)

print("Gini Accuracy:", round(gini_acc, 2))
print("Entropy Accuracy:", round(entropy_acc, 2))

# =========================
# Overfitting Check (Depth Analysis)
# =========================
depths = range(1, 8)
train_acc = []
test_acc = []

for d in depths:
    model = DecisionTreeClassifier(max_depth=d)
    model.fit(X_train, y_train)

    train_acc.append(accuracy_score(y_train, model.predict(X_train)))
    test_acc.append(accuracy_score(y_test, model.predict(X_test)))

# Best depth
best_depth = depths[np.argmax(test_acc)]
print("\nBest Depth:", best_depth)

# Plot
plt.plot(depths, train_acc, marker='o', label="Train")
plt.plot(depths, test_acc, marker='o', label="Test")
plt.xlabel("Depth")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.show()