from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline

def build_bagging(preprocessor, n_estimators=50, max_depth=6, random_state=42):
    """
    Builds a Bagging ensemble using DecisionTree as the base model.
    Updated for scikit-learn 1.4+ (uses estimator= instead of base_estimator=).
    """

    base_model = DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=random_state
    )

    bag = BaggingClassifier(
        estimator=base_model,          # UPDATED FOR SKLEARN 1.4+
        n_estimators=n_estimators,
        bootstrap=True,
        oob_score=True,
        n_jobs=-1,
        random_state=random_state
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("bagging", bag)
    ])

    return model
