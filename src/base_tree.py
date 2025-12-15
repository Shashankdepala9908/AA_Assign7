from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from data_load import load_kaggle_dataset
from preprocess import build_preprocessor

RANDOM_STATE = 42
TEST_SIZE = 0.2

def train_baseline():

    X, y = load_kaggle_dataset()
    preprocessor = build_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    clf = DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE)

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf)
    ])

    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test
