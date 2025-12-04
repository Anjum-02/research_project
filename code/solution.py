import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

def load_data():
    df = pd.read_csv("data/dataset.csv")
    X = df.drop("target", axis=1)
    y = df["target"]
    return X, y

def build_model():
    return RandomForestClassifier(n_estimators=100, random_state=42)

def train_model():
    X, y = load_data()
    model = build_model()
    model.fit(X, y)
    return model

if __name__ == "__main__":
    print("Training model from solution.py...")
    train_model()
    print("Done.")
