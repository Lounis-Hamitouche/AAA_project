# Métriques du projet. La classe positive est rare, donc pas d'accuracy :
# - PR-AUC (average precision), métrique principale
# - rappel quand on impose une précision d'au moins 50 % (métrique métier)
# - F1 au seuil par défaut de 0.5
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer, precision_recall_curve
from sklearn.model_selection import cross_validate

MIN_PRECISION = 0.5


def threshold_at_precision(y_true, y_scores, min_precision=MIN_PRECISION):
    # comme dans le cours : premier seuil où la précision atteint 50 %, c'est là que le rappel est le plus haut
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    ok = precisions[:-1] >= min_precision
    if not ok.any():
        return np.inf, np.nan, 0.0
    idx = ok.argmax()
    return thresholds[idx], precisions[idx], recalls[idx]


def recall_at_precision(y_true, y_scores):
    return threshold_at_precision(y_true, y_scores)[2]


SCORING = {
    "pr_auc": "average_precision",
    "recall_p50": make_scorer(recall_at_precision, response_method="predict_proba"),
    "f1": make_scorer(f1_score, zero_division=0),
}


def cv_table(models, X, y, groups, cv):
    # cross-validation par jour de chaque modèle, résultats moyenne ± écart-type
    rows = {}
    for name, model in models.items():
        cv_res = cross_validate(model, X, y, cv=cv, groups=groups, scoring=SCORING, return_train_score=True)
        row = {}
        for metric in SCORING:
            scores = cv_res["test_" + metric]
            row[metric] = f"{scores.mean():.3f} ± {scores.std():.3f}"
        row["pr_auc_train"] = round(cv_res["train_pr_auc"].mean(), 3)
        row["fit_time (s)"] = round(cv_res["fit_time"].mean(), 1)
        rows[name] = row
        print(name, "ok")
    return pd.DataFrame(rows).T
