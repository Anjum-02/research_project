import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from joblib import load
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/dataset.csv")
X = df.drop("target", axis=1)
y = df["target"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Load model
model = load("models/model.pkl")

# Predictions
y_pred = model.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(cm)
disp.plot()
plt.savefig("visuals/confusion_matrix.png")
plt.close()

print("Evaluation Complete. Confusion matrix saved.")
