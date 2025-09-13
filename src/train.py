import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from . import utils

def run(input_path="data/processed.csv", model_path="models/kmeans.pkl", max_k=10):
    # Load processed data
    df = utils.load_data(input_path)
    X = df.drop("CustomerID", axis=1)

    # 1️⃣ Elbow Method: compute inertia for k=1 to max_k
    inertia = []
    for k in range(1, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42)
        model.fit(X)
        inertia.append(model.inertia_)

    # Plot Elbow curve
    plt.figure(figsize=(8,6))
    plt.plot(range(1, max_k + 1), inertia, marker='o')
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Inertia (Sum of Squared Distances)")
    plt.title("Elbow Method For Optimal k")
    plt.xticks(range(1, max_k + 1))
    plt.show()

    # 2️⃣ Silhouette Scores for k=2 to max_k
    sil_scores = []
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42)
        labels = model.fit_predict(X)
        score = silhouette_score(X, labels)
        sil_scores.append(score)

    # Plot Silhouette scores
    plt.figure(figsize=(8,6))
    plt.plot(range(2, max_k + 1), sil_scores, marker='o', color='green')
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Scores for Different k")
    plt.xticks(range(2, max_k + 1))
    plt.show()

    # 3️⃣ Suggest best k automatically
    best_k = sil_scores.index(max(sil_scores)) + 2  # +2 because k starts from 2
    print(f"Suggested number of clusters based on silhouette score: {best_k}")

    # 4️⃣ Train final KMeans
    final_model = KMeans(n_clusters=best_k, random_state=42)
    df["Cluster"] = final_model.fit_predict(X)

    # 5️⃣ Save model and clustered data
    utils.save_model(final_model, model_path)
    utils.save_data(df, "data/clustered.csv")

    print(f"Model trained with k={best_k} clusters.")
    return final_model, df
