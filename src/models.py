# Les 5 modèles du cours, avec leurs paramètres par défaut.
# Scaling seulement pour les modèles qui en ont besoin (régression logistique, KNN).
# HistGradientBoosting gère les NaN tout seul, pas besoin d'imputer.
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED


def make_models():
    return {
        "log_reg": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)
        ),
        "knn": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier()),
        "tree": make_pipeline(SimpleImputer(strategy="median"), DecisionTreeClassifier(random_state=SEED)),
        "forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_jobs=-1, random_state=SEED)),
        "hgb": HistGradientBoostingClassifier(random_state=SEED),
    }
