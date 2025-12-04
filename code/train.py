import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from joblib import dump
import matplotlib.pyplot as plt

# 🔥 Auto-create folders if missing
os.makedirs("models", exist_ok=True)
os.makedirs("visuals", exist_ok=True)

# Load dataset
df = pd.read_csv("data/dataset.csv")
X = df.drop("target", axis=1)
y = df["target"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model safely
dump(model, os.path.join("models", "model.pkl"))

# Accuracy results
train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)

print("Training Accuracy:", train_acc)
print("Testing Accuracy:", test_acc)

# Save accuracy plot
plt.figure()
plt.bar(["Train", "Test"], [train_acc, test_acc])
plt.ylabel("Accuracy")
plt.title("Model Accuracy")
plt.savefig(os.path.join("visuals", "accuracy_plot.png"))
plt.close()

