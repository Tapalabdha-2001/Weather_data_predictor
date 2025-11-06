import pickle
import pandas as pd
from sklearn.metrics import classification_report

def evaluate(input_path, model_path):
    df = pd.read_csv(input_path)
    X = df.drop(columns=["prognosis"])
    y = df["prognosis"]

    model = pickle.load(open(model_path, "rb"))
    y_pred = model.predict(X)

    print(classification_report(y, y_pred))

if __name__ == "__main__":
    evaluate("data/processed.csv", "models/best_model.pkl")
