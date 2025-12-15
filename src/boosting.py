from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline

def build_adaboost(preprocessor, n_estimators=100, learning_rate=0.5, random_state=42):
    """
    Builds AdaBoost with decision stumps.
    Updated for scikit-learn 1.4+ by replacing base_estimator with estimator.
    """

    stump = DecisionTreeClassifier(max_depth=1, random_state=random_state)

    ada = AdaBoostClassifier(
        estimator=stump,               # UPDATED FOR SKLEARN 1.4+
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=random_state
    )

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("adaboost", ada)
    ])


def build_gradient_boosting(preprocessor, n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42):
    """
    Gradient Boosting (compatible with all sklearn versions).
    """

    gb = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state
    )

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("gb", gb)
    ])
