"""Logistic Regression following Tutorial 3."""
import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

class LogisticRegression:
    def __init__(self, learning_rate=0.01, epochs=100, batch_size=256, seed=42):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.X = None
        self.X_scaled = None
        self.y = None
        # Learned values are populated by fit once the feature count is known.
        self.mean = None
        self.std = None
        self.w = None
        self.b = None
        self.loss_history = []

    def fit(self, X, y):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float)
        
        # Estimate scaling from training data only; constant columns stay zero.
        self.mean = self.X.mean(axis=0)
        self.std = self.X.std(axis=0)
        self.std[self.std == 0] = 1.0
        self.X_scaled = (self.X - self.mean) / self.std

        self.w = np.zeros(self.X.shape[1])
        self.b = 0.0
        self.loss_history = []

        rng = np.random.default_rng(self.seed)
        for epoch in range(self.epochs):
            order = rng.permutation(len(self.X))
            for start in range(0, len(self.X), self.batch_size):
                batch = order[start:start + self.batch_size]
                errors = self.sigmoid(self.X_scaled[batch] @ self.w + self.b) - self.y[batch]
                dw = self.X_scaled[batch].T @ errors / len(batch)
                db = np.mean(errors)
                self.w -= self.learning_rate * dw
                self.b -= self.learning_rate * db
            loss = self.cross_entropy(self.X, self.y)
            if not np.isfinite(loss):
                raise ValueError("Nonfinite loss; reduce the learning rate.")
            self.loss_history.append(loss)
        return self

    def sigmoid(self, z):
        return np.exp(-np.logaddexp(0, -np.asarray(z)))

    def cross_entropy(self, X, y):
        X_scaled = (np.asarray(X, dtype=float) - self.mean) / self.std
        z = X_scaled @ self.w + self.b
        return np.mean(np.logaddexp(0, z) - np.asarray(y) * z)

    def predict_probability(self, X):
        X_raw = np.asarray(X, dtype=float)
        X_scaled = (X_raw - self.mean) / self.std
        p = self.sigmoid(X_scaled @ self.w + self.b)
        return p

    def predict(self, X, threshold=0.5):
        return (self.predict_probability(X) >= threshold).astype(int)

class FeedForwardNet(nn.Module):
    def __init__(self, input_size, neurons_per_layer=(32, 16)):
        super(FeedForwardNet, self).__init__()

        if not neurons_per_layer:
            raise ValueError("Provide at least one hidden layer")

        self.hidden_layers = nn.ModuleList()
        previous_size = input_size
        for neurons in neurons_per_layer:
            self.hidden_layers.append(nn.Linear(previous_size, neurons))
            previous_size = neurons

        self.relu = nn.ReLU()
        self.fc_out = nn.Linear(previous_size, 1)

    def forward(self, x):
        for layer in self.hidden_layers:
            x = self.relu(layer(x))
        x = self.fc_out(x)
        return x

class RandomForestModel:
    # Wraps scikit-learn's random forest so it has the same methods as the other models
    def __init__(self, n_estimators=300, max_depth=None, min_samples_leaf=1, max_features="sqrt", seed=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self.forest = None

    def fit(self, X, y):
        # Trees split on raw values, so no feature scaling is needed
        self.forest = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.seed,
            n_jobs=-1,
        )
        self.forest.fit(np.asarray(X, dtype=float), np.asarray(y))
        return self

    def predict_probability(self, X):
        # Column 1 is the probability of a goal
        return self.forest.predict_proba(np.asarray(X, dtype=float))[:, 1]

    def predict(self, X, threshold=0.5):
        return (self.predict_probability(X) >= threshold).astype(int)

    def cross_entropy(self, X, y):
        # A leaf with only goals or only misses gives a probability of exactly 0 or 1, so clip to keep log finite
        p = np.clip(self.predict_probability(X), 1e-12, 1 - 1e-12)
        y = np.asarray(y)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def feature_importances(self, feature_names):
        return pd.Series(self.forest.feature_importances_, index=feature_names).sort_values(ascending=False)

class ConstantBaseline:
    def __init__(self, majority=False):
        self.majority = majority
        self.X = None
        self.y = None
        self.probability = None

    def fit(self, X, y):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.probability = float(np.mean(self.y))
        if self.majority:
            self.probability = float(self.probability > 0.5)
        return self

    def predict_probability(self, X):
        p = np.full(len(X), self.probability)
        return p
    
    def cross_entropy(self, X, y):
        # Clip hard baseline probabilities so log(0) stays finite.
        p = np.clip(self.predict_probability(X), 1e-12, 1 - 1e-12)
        y = np.asarray(y)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def make_baselines():
    return {"majority": ConstantBaseline(majority=True), "constant_probability": ConstantBaseline()}
