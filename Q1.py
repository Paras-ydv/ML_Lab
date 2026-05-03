import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load CSV file
df = pd.read_csv("students.csv")

# Display original data
print("Original Data:\n")
print(df)

# Basic statistics
print("\nBasic Statistics:\n")
print(df.describe())

# Handle missing values (fill with mean)
df_filled = df.fillna(df.mean(numeric_only=True))

print("\nAfter Handling Missing Values:\n")
print(df_filled)

# Visualization (Math scores)
plt.figure()
plt.plot(df_filled["Math"], marker='o')

plt.title("Math Scores")
plt.xlabel("Student Index")
plt.ylabel("Marks")

plt.show()