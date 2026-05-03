import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, f1_score

# -----------------------------
# 1) Load Dataset
# -----------------------------
data = load_breast_cancer()
X, y = data.data, data.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 2) Models
# -----------------------------
dt = DecisionTreeClassifier(random_state=42)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

lr = LogisticRegression(max_iter=1000)
svc = SVC(probability=True)

# Voting Classifier
voting_clf = VotingClassifier(
    estimators=[
        ('lr', lr),
        ('rf', rf),
        ('svc', svc)
    ],
    voting='soft'
)

models = {
    "Decision Tree": dt,
    "Random Forest": rf,
    "Voting Classifier": voting_clf
}

results = {}

# -----------------------------
# 3) Training + Evaluation
# -----------------------------
for name, model in models.items():

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', model)
    ])

    # Cross-validation
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=5)

    # Train model
    pipe.fit(X_train, y_train)

    # Predict
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results[name] = acc

    print(f"\n{name}")
    print("CV Accuracy:", round(cv_scores.mean(), 4))
    print("Test Accuracy:", round(acc, 4))
    print("F1 Score:", round(f1, 4))

# -----------------------------
# 4) Visualization
# -----------------------------
plt.figure(figsize=(8,5))
plt.bar(results.keys(), results.values())

plt.ylabel("Accuracy Score")
plt.title("Performance Comparison")

plt.ylim(0.9, 1.0)
plt.show()