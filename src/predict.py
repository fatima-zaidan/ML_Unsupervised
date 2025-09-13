import pandas as pd
from . import utils

def run(new_data: pd.DataFrame, model_path="models/kmeans.pkl"):
    model = utils.load_model(model_path)
    clusters = model.predict(new_data.drop("CustomerID", axis=1))
    new_data["Cluster"] = clusters
    return new_data
