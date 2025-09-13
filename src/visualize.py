import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from . import utils

def run(input_path="data/clustered.csv"):
    df = utils.load_data(input_path)

    # Plot: Income vs Spending
    plt.figure(figsize=(8,6))
    sns.scatterplot(data=df, x="Annual_Income_(k$)", y="Spending_Score",
                    hue="Cluster", palette="Set2")
    plt.title("Clusters by Income & Spending Score")
    plt.show()

    # PCA for all features
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(df.drop(["CustomerID", "Cluster"], axis=1))
    df["PCA1"], df["PCA2"] = reduced[:,0], reduced[:,1]

    plt.figure(figsize=(8,6))
    sns.scatterplot(data=df, x="PCA1", y="PCA2", hue="Cluster", palette="Set1")
    plt.title("Customer Segments (PCA)")
    plt.show()
