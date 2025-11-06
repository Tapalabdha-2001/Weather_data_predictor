import pandas as pd
import json
import yaml
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

def train(input_path, model_output, metrics_output, params_path="params.yaml"):
    with open(params_path) as f:
        params = yaml.safe_load(f)

    df = pd.read_csv(input_path)
    X = df.drop(columns=["prognosis"])
    y = df["prognosis"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=params["split"]["test_size"], random_state=42)
    model = RandomForestClassifier(n_estimators=params["model"]["n_estimators"], random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred, average="weighted")
    }

    with open(metrics_output, "w") as f:
        json.dump(metrics, f, indent=4)

    pickle.dump(model, open(model_output, "wb"))

if __name__ == "__main__":
    train("data/processed.csv", "models/best_model.pkl", "metrics/results.json")
