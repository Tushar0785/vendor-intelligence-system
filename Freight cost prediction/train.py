import joblib
from pathlib import Path

from data_preprocessing import (
    load_vendor_invoice_data,
    prepare_features,
    split_data
)

from model_evaluation import (
    linear_regression,
    decision_tree_regressor,
    random_forest_regressor,
    evaluate
)


def main():

    db_path =  Path(__file__).resolve().parent.parent / "data" / "inventory.db"
    model_dir = Path('models')
    model_dir.mkdir(exist_ok=True)

    # Load data
    df = load_vendor_invoice_data(db_path)

    # Prepare data
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Train models
    lr_model = linear_regression(X_train, y_train)
    dt_model = decision_tree_regressor(X_train, y_train)
    rf_model = random_forest_regressor(X_train, y_train)

    # Evaluate models
    results = []
    results.append(evaluate(lr_model, X_test, y_test, "Linear Regression"))
    results.append(evaluate(dt_model, X_test, y_test, "Decision Tree Regressor"))
    results.append(evaluate(rf_model, X_test, y_test, "Random Forest Regressor"))

    # Select best model
    best_model_info = min(results, key=lambda x: x['mae'])
    best_model_name = best_model_info['model_name']

    best_model = {
        "Linear Regression":lr_model,
        "Decision Tree Regressor":dt_model,
        "Random Forest Regressor":rf_model
    }[best_model_name]

    # Save best model
    model_path = model_dir / "predict_freight_model.pkl"
    joblib.dump(best_model, model_path)

    print(f"\nBest model: {best_model_name}")
    print(f"\nModel path: {model_path}")


if __name__ == "__main__":
    main()