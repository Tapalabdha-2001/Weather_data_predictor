import pandas as pd
import numpy as np
import yaml
from sklearn.preprocessing import LabelEncoder

def preprocess(input_path, output_path, params_path="params.yaml"):
    with open(params_path) as f:
        params = yaml.safe_load(f)

    df = pd.read_csv(input_path)

    # Feature Engineering
    bins = [0, 2, 12, 19, 60, 100]
    labels = ['Baby', 'Child', 'Teen', 'Adult', 'Elderly']
    df['Age_group'] = pd.cut(df['Age'], bins=bins, labels=labels, right=True)
    df.drop(columns=['Age'], inplace=True)
    df['Age_group'] = df['Age_group'].map({'Baby':0, 'Child':1, 'Teen':2, 'Adult':3, 'Elderly':4}).astype(int)

    symptoms = params['symptoms']
    available_symptoms = [s for s in symptoms if s in df.columns]
    df['total_symptoms'] = df[available_symptoms].sum(axis=1)

    le = LabelEncoder()
    df['prognosis'] = le.fit_transform(df['prognosis'])
    df.to_csv(output_path, index=False)

if __name__ == "__main__":
    preprocess("data/weather_data.csv", "data/processed.csv")
