# Les deux baselines à battre :
# - DummyClassifier : prédit toujours la classe majoritaire
# - une règle "experte" tirée de l'EDA : jour off, entre 11 h et 17 h, et charge résiduelle FR basse
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier


class ExpertRule(ClassifierMixin, BaseEstimator):
    # rien n'est appris : le seuil de 30 GW vient de l'EDA sur le train
    def __init__(self, residual_max=30000, hour_min=11, hour_max=17):
        self.residual_max = residual_max
        self.hour_min = hour_min
        self.hour_max = hour_max

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        # on retrouve l'heure à partir de hour_sin et hour_cos
        hour = np.round(np.arctan2(X["hour_sin"], X["hour_cos"]) * 24 / (2 * np.pi)) % 24
        is_midday = (hour >= self.hour_min) & (hour <= self.hour_max)
        rule = (X["is_offday"] == 1) & is_midday & (X["fr_residual_fc"] < self.residual_max)
        return rule.astype(int).to_numpy()

    def predict_proba(self, X):
        y_pred = self.predict(X)
        return np.column_stack([1 - y_pred, y_pred])


def make_baselines():
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "regle_experte": ExpertRule(),
    }
