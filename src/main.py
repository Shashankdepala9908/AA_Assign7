from base_tree import train_baseline
from bagging import build_bagging
from boosting import build_adaboost, build_gradient_boosting
from evaluate import compute_metrics, print_metrics, cv_stability
from preprocess import build_preprocessor
from data_load import load_kaggle_dataset
import joblib
import os

def run():

    # ==== Baseline ====
    baseline_model, X_train, X_test, y_train, y_test = train_baseline()
    y_pred_baseline = baseline_model.predict(X_test)
    baseline_metrics = compute_metrics(y_test, y_pred_baseline)
    print_metrics("Baseline Decision Tree", baseline_metrics)

    # ==== Bagging ====
    preprocessor = baseline_model.named_steps["preprocessor"]
    bag_model = build_bagging(preprocessor)
    bag_model.fit(X_train, y_train)
    y_pred_bag = bag_model.predict(X_test)
    bag_metrics = compute_metrics(y_test, y_pred_bag)
    print_metrics("Bagging", bag_metrics)

    # OOB Score
    try:
        print("Bagging OOB Score:", bag_model.named_steps["bagging"].oob_score_)
    except:
        pass

    # ==== Boosting (AdaBoost) ====
    ada_model = build_adaboost(preprocessor)
    ada_model.fit(X_train, y_train)
    y_pred_ada = ada_model.predict(X_test)
    ada_metrics = compute_metrics(y_test, y_pred_ada)
    print_metrics("AdaBoost", ada_metrics)

    # ==== Gradient Boosting ====
    gb_model = build_gradient_boosting(preprocessor)
    gb_model.fit(X_train, y_train)
    y_pred_gb = gb_model.predict(X_test)
    gb_metrics = compute_metrics(y_test, y_pred_gb)
    print_metrics("Gradient Boosting", gb_metrics)

    # ==== CV Stability ====
    print("\n=== Model Stability (5-Fold CV F1 Macro) ===")
    base_mean, base_std = cv_stability(baseline_model, X_train, y_train)
    bag_mean, bag_std = cv_stability(bag_model, X_train, y_train)
    ada_mean, ada_std = cv_stability(ada_model, X_train, y_train)
    gb_mean, gb_std = cv_stability(gb_model, X_train, y_train)

    print(f"Baseline: {base_mean:.4f} ± {base_std:.4f}")
    print(f"Bagging:  {bag_mean:.4f} ± {bag_std:.4f}")
    print(f"AdaBoost: {ada_mean:.4f} ± {ada_std:.4f}")
    print(f"GradBoost:{gb_mean:.4f} ± {gb_std:.4f}")

    # ==== Save Models ====
    os.makedirs("models", exist_ok=True)
    joblib.dump(baseline_model, "models/baseline.pkl")
    joblib.dump(bag_model, "models/bagging.pkl")
    joblib.dump(ada_model, "models/adaboost.pkl")
    joblib.dump(gb_model, "models/gradboost.pkl")

    print("\nModels saved!")

if __name__ == "__main__":
    run()
