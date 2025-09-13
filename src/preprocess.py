import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from . import utils

def run(input_path="data/mall_customers.csv", output_path="data/processed.csv"):
    df = utils.load_data(input_path)

    # Encode Gender
    le = LabelEncoder()
    df["Gender"] = le.fit_transform(df["Genre"])  # Male=1, Female=0
    df.drop("Genre", axis=1, inplace=True)

    # Select features
    features = df[["Gender", "Age", "Annual_Income_(k$)", "Spending_Score"]]

    # Scale
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    processed = pd.DataFrame(scaled, columns=features.columns)
    processed["CustomerID"] = df["CustomerID"]

    utils.save_data(processed, output_path)
    return processed
