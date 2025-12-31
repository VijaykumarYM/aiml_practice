import numpy as np
from collections import defaultdict, Counter
from sklearn.metrics import confusion_matrix,classification_report

class NaiveBayesPseudocode:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.class_prob = Counter()
        self.feature_prob = {c: Counter() for c in self.classes}

        total_examples = len(y)

        # === Training Phase ===
        for xi, yi in zip(X, y):
            # Update class count
            self.class_prob[yi] += 1

            # Tokenize or preprocess (here assume xi is already a list of features)
            features = xi  

            # Count features for this class
            for f in features:
                self.feature_prob[yi][f] += 1

        # Normalize feature probabilities
        self.total_unique_features = len(
            set(f for cls in self.feature_prob for f in self.feature_prob[cls])
        )

        # Compute total features per class
        self.total_features_per_class = {
            c: sum(self.feature_prob[c].values()) for c in self.classes
        }

        # Convert class counts → class probabilities
        self.class_prob = {
            c: self.class_prob[c] / total_examples for c in self.classes
        }

    def predict(self, X_test):
        predictions = []
        for x in X_test:
            predictions.append(self._predict_single(x))
        return np.array(predictions)

    def _predict_single(self, x):
        scores = {}

        for c in self.classes:
            # log(class probability)
            score = np.log(self.class_prob[c])

            # For each feature in test example
            for f in x:
                # Laplace smoothing
                count_f = self.feature_prob[c][f]  
                numerator = count_f + 1
                denominator = self.total_features_per_class[c] + self.total_unique_features
                score += np.log(numerator / denominator)

            scores[c] = score

        # Return class with highest score
        return max(scores, key=scores.get)

# ==============================
# Example on text-like features
# ==============================

# Convert numeric iris data to categorical bins for demonstration
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X_raw = iris.data
y = iris.target

# Convert numerical data to categories (bins)
X = []
for row in X_raw:
    X.append([f"f{i}_{int(v//1)}" for i, v in enumerate(row)])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

nb = NaiveBayesPseudocode()
nb.fit(X_train, y_train)

y_pred = nb.predict(X_test)

# Accuracy
from sklearn.metrics import accuracy_score
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
