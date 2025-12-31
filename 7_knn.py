import numpy as np
import pandas as pd
from math import sqrt
from sklearn.datasets import load_wine     # <-- using WINE dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report


# ----------------------------------------------------
# Euclidean Distance
# ----------------------------------------------------
def euclidean_distance(x1, x2):
    return sqrt(np.sum((x1 - x2) ** 2))


# ----------------------------------------------------
# Manual KNN
# ----------------------------------------------------
def knn_predict(x_test, X_train, y_train, K):

    distances = []

    # Compute distance to every training point
    for i in range(len(X_train)):
        dist = euclidean_distance(x_test, X_train[i])
        distances.append((dist, y_train[i]))

    # Sort by smallest distance
    distances.sort(key=lambda x: x[0])

    # Select K nearest neighbors
    nearest_neighbors = distances[:K]

    # Count class votes
    class_votes = {}
    for _, cls in nearest_neighbors:
        class_votes[cls] = class_votes.get(cls, 0) + 1

    # Return class with highest votes
    return max(class_votes, key=class_votes.get)



# ----------------------------------------------------
# MAIN PROGRAM
# ----------------------------------------------------
def main():

    # Load WINE dataset
    data = load_wine()
    X = data.data
    y = data.target

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=1/3, random_state=0
    )

    K = 5  # choose K

    predictions = []
    for sample in X_test:
        pred = knn_predict(sample, X_train, y_train, K)
        predictions.append(pred)

    predictions = np.array(predictions)

    # Accuracy
    accuracy = np.mean(predictions == y_test) * 100
    print("\nAccuracy:", accuracy, "%")

    # ------------------------------------------------
    # Confusion Matrix
    # ------------------------------------------------
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # ------------------------------------------------
    # Classification Report
    # ------------------------------------------------
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))



# Correct main entry point
if __name__ == "__main__":
    main()
